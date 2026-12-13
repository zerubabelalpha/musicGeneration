from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import (
    FrozenSet,
    Generic,
    Iterable,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
)

_logger = logging.getLogger(__name__)

from aimusic.core.config import DecodeConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey, allocate_named_keys, random_unit
from aimusic.core.vocab import (
    ChordToken,
    GrooveToken,
    Vocabularies,
    validate_vocabulary_compatibility,
)
from aimusic.theory.tonal import (
    chord_pitch_classes,
    diatonic_pitch_classes,
    get_fifth_steps,
    is_minorish,
    pc,
)


DEFAULT_TICKS_PER_BEAT = 480
DRUM_PITCHES = {
    "kick": 36,
    "snare": 38,
    "hat_closed": 42,
    "hat_open": 46,
    "crash": 49,
    "tom_high": 50,
    "tom_mid": 47,
    "tom_low": 45,
}
# Onsets within one beat, as fractions of the beat, per (groove family,
# subdivision). Swing delays the offbeat to the triplet position.
GROOVE_ONSETS = {
    ("straight", 8): (0.0, 0.5),
    ("straight", 16): (0.0, 0.25, 0.5, 0.75),
    ("syncopated", 8): (0.0, 0.75),
    ("syncopated", 16): (0.0, 0.25, 0.75),
    ("swing", 8): (0.0, 2 / 3),
}
PHRASE_BARS = 4


# ---------------------------------------------------------------------------
# REQ-11: pure state/window/RNG track-generator contract.
#
# Each track generator (`gen_bass`, `gen_comping`, `gen_lead`, `gen_drums`)
# is a pure function of exactly:
#   - `state`          the current beat's structural BeatState,
#   - `window`         read-only local context (prev/next states, section),
#   - `decoder_state`  explicit per-track memory (voice-leading, motif, ...),
#   - `key`            an RNGKey scoped to this track's own stream,
#   - `decode_config` / `vocabularies` / `edo` / `ticks_per_beat`.
# It returns a `TrackStepResult`: the events for that one beat, the next
# decoder state, and the advanced key. No track generator loops over a path,
# mutates shared/closure state, or reads another track's state or key.
# Composition into full-path tracks (looping + windowing + decoder-state
# threading) lives entirely in `_run_track`, below.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeatWindow:
    """Read-only local context around one beat in a path.

    `beat_index` / `total_beats` give position; `prev_state` / `next_state`
    are the immediate structural neighbors (``None`` at a path boundary);
    `is_first_beat` / `is_last_beat` / `is_phrase_start` / `is_phrase_end`
    summarize section context so a generator never needs the whole path to
    know where it sits in it.
    """

    beat_index: int
    total_beats: int
    prev_state: Optional[BeatState]
    next_state: Optional[BeatState]
    is_first_beat: bool
    is_last_beat: bool
    is_phrase_start: bool
    is_phrase_end: bool


@dataclass(frozen=True)
class BassDecoderState:
    """Explicit voice-leading memory for `gen_bass`."""

    prev_pitch: Optional[int] = None


@dataclass(frozen=True)
class CompingDecoderState:
    """Explicit voicing memory for `gen_comping`."""

    previous_voicing: Tuple[int, ...] = ()


@dataclass(frozen=True)
class LeadDecoderState:
    """Explicit voice-leading memory for `gen_lead`."""

    prev_pitch: Optional[int] = None


@dataclass(frozen=True)
class DrumDecoderState:
    """`gen_drums` needs no cross-beat memory today; kept explicit (rather
    than omitted) so all four tracks share one composition contract."""


DecoderStateT = TypeVar("DecoderStateT")


@dataclass(frozen=True)
class TrackStepResult(Generic[DecoderStateT]):
    """One beat's output from a pure track generator."""

    events: Tuple[NoteEvent, ...]
    decoder_state: DecoderStateT
    key: RNGKey


class TrackGenerator(Protocol[DecoderStateT]):
    """Shared per-beat contract every track generator implements."""

    def __call__(
        self,
        state: BeatState,
        window: BeatWindow,
        *,
        decoder_state: DecoderStateT,
        key: RNGKey,
        decode_config: DecodeConfig,
        vocabularies: Vocabularies,
        edo: int,
        ticks_per_beat: int,
    ) -> TrackStepResult[DecoderStateT]:
        ...


def _build_windows(states: Sequence[BeatState]) -> Tuple[BeatWindow, ...]:
    total = len(states)
    windows = []
    for beat_index, state in enumerate(states):
        prev_state = states[beat_index - 1] if beat_index > 0 else None
        next_state = states[beat_index + 1] if beat_index + 1 < total else None
        windows.append(
            BeatWindow(
                beat_index=beat_index,
                total_beats=total,
                prev_state=prev_state,
                next_state=next_state,
                is_first_beat=beat_index == 0,
                is_last_beat=beat_index == total - 1,
                is_phrase_start=state.boundary_lvl > 0 and prev_state is None,
                is_phrase_end=state.boundary_lvl > 0 and next_state is None,
            )
        )
    return tuple(windows)


def _activation_unit(
    key: RNGKey, decode_config: DecodeConfig, window: BeatWindow, slot: int = 0
) -> Tuple[float, RNGKey]:
    """Per-beat activation draw in [0, 1), plus the advanced key.

    By default (`deterministic_activation=False`) this is a seeded random
    unit drawn from `key`, so rhythm varies with the seed. Setting it True
    uses the fixed beat-index hash (``slot`` selects a sub-beat onset), which
    is key-independent and still advances the key once per draw.
    """
    if decode_config.deterministic_activation:
        return ((window.beat_index * 37 + slot * 53) % 100) / 100.0, key.next_key()
    return random_unit(key)


def _phrase_unit(
    key: RNGKey, decode_config: DecodeConfig, window: BeatWindow, beats_per_bar: int, name: str
) -> float:
    """Draw in [0, 1) shared by every bar of a PHRASE_BARS phrase, so patterns repeat in it.

    Keyed by the track seed (constant across beats) and the phrase index, so it
    needs no decoder state; the fixed policy uses seed 0 and stays key-independent.
    """
    phrase = window.beat_index // (PHRASE_BARS * beats_per_bar)
    seed = 0 if decode_config.deterministic_activation else key.seed
    unit, _ = random_unit(RNGKey(seed=seed).derive(f"{name}.{phrase}"))
    return unit


def _plays_beat(
    key: RNGKey, decode_config: DecodeConfig, window: BeatWindow, beats_per_bar: int,
    density: float, *, strong: bool, track: str, beat_in_bar: int,
) -> bool:
    """Strong beats always sound; weak beats follow the phrase's pattern at ``density``."""
    if density <= 0.0:
        return False
    return strong or _phrase_unit(key, decode_config, window, beats_per_bar,
                                  f"{track}.{beat_in_bar}") < density


def _key_scale(state: BeatState, vocabularies: Vocabularies, edo: int) -> FrozenSet[int]:
    return diatonic_pitch_classes(vocabularies.keys.token_for_id(state.key_id).root_pc, edo)


def _scale_step(pitch: int, direction: int, scale: FrozenSet[int], edo: int) -> int:
    """Nearest pitch from ``pitch`` in ``direction`` whose pitch class is in ``scale``."""
    step = pitch + direction
    while pc(step, edo) not in scale and abs(step - pitch) < edo:
        step += direction
    return step


def _run_track(
    states: Sequence[BeatState],
    windows: Sequence[BeatWindow],
    *,
    key: RNGKey,
    initial_decoder_state: DecoderStateT,
    generator: TrackGenerator[DecoderStateT],
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int,
    ticks_per_beat: int,
) -> Tuple[Tuple[NoteEvent, ...], RNGKey, DecoderStateT]:
    """Compose a full-path track from a pure per-beat `TrackGenerator`.

    This is the *only* place that loops over a path for a track and the
    *only* place decoder state and key are threaded from one beat to the
    next -- there is no other mutable state anywhere in the pipeline.
    """
    events: list[NoteEvent] = []
    decoder_state = initial_decoder_state
    for state, window in zip(states, windows):
        step = generator(
            state,
            window,
            decoder_state=decoder_state,
            key=key,
            decode_config=decode_config,
            vocabularies=vocabularies,
            edo=edo,
            ticks_per_beat=ticks_per_beat,
        )
        events.extend(step.events)
        decoder_state = step.decoder_state
        key = step.key
    return tuple(events), key, decoder_state


def _require_non_empty_path(path: Sequence[BeatState]) -> Tuple[BeatState, ...]:
    items = tuple(path)
    if not items:
        raise ValueError("path must not be empty.")
    if any(not isinstance(state, BeatState) for state in items):
        raise TypeError("path must contain only BeatState instances.")
    return items


def _decode_states(
    path: Sequence[BeatState],
    *,
    include_terminal_state: bool,
) -> Tuple[BeatState, ...]:
    states = _require_non_empty_path(path)
    if include_terminal_state or len(states) == 1:
        return states
    return states[:-1]


def _groove_token(state: BeatState, vocabularies: Vocabularies) -> GrooveToken:
    return vocabularies.grooves.token_for_id(state.groove_id)


def _chord_token(state: BeatState, vocabularies: Vocabularies) -> ChordToken:
    return vocabularies.chords.token_for_id(state.chord_id)


def _role_label(state: BeatState, vocabularies: Vocabularies) -> str:
    return vocabularies.roles.token_for_id(state.role_id).label


def _head_label(state: BeatState, vocabularies: Vocabularies) -> str:
    return vocabularies.heads.token_for_id(state.head_id).label


def _meter_beats(state: BeatState, vocabularies: Vocabularies) -> int:
    return vocabularies.meters.token_for_id(state.meter_id).beats_per_bar


def _strong_beats(state: BeatState, vocabularies: Vocabularies) -> Tuple[int, ...]:
    return vocabularies.meters.token_for_id(state.meter_id).strong_beats


def _tension_level(state: BeatState, vocabularies: Vocabularies) -> float:
    role = _role_label(state, vocabularies)
    tension = 0.2 + (0.18 * state.boundary_lvl)
    if role == "prep":
        tension += 0.15
    elif role == "change":
        tension += 0.2
    elif role == "cad":
        tension += 0.28
    return min(1.0, tension)


def _unit_to_velocity(tension: float, decode_config: DecodeConfig) -> float:
    low, high = decode_config.tension_velocity_range
    return low + ((high - low) * tension)


def _unit_to_expression(tension: float, decode_config: DecodeConfig) -> float:
    low, high = decode_config.tension_expression_range
    return low + ((high - low) * tension)


def build_subbeat_grid(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> Tuple[Tuple[int, ...], ...]:
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    if ticks_per_beat % resolved_decode.subbeats_per_beat != 0:
        raise ValueError("ticks_per_beat must be divisible by subbeats_per_beat.")
    step = ticks_per_beat // resolved_decode.subbeats_per_beat
    grids = []
    for beat_index, _ in enumerate(states):
        start = beat_index * ticks_per_beat
        grids.append(
            tuple(
                start + (step * offset)
                for offset in range(resolved_decode.subbeats_per_beat)
            )
        )
    return tuple(grids)


def _groove_onsets(
    groove: GrooveToken, subbeats_per_beat: int, ticks_per_beat: int
) -> Tuple[int, ...]:
    """Tick offsets within one beat for a groove.

    Straight and syncopated onsets snap to the sub-beat grid; swing keeps its
    delayed (triplet) offbeat off-grid, since that delay is what swing is.
    """
    fractions = GROOVE_ONSETS.get((groove.family, groove.subdivision), (0.0,))
    if groove.family == "swing":
        ticks = (round(f * ticks_per_beat) for f in fractions)
    else:
        step = ticks_per_beat // subbeats_per_beat
        ticks = (round(f * subbeats_per_beat) * step for f in fractions)
    return tuple(dict.fromkeys(t for t in ticks if t < ticks_per_beat))


def _fit_pitch_to_register(pitch_pc: int, register: tuple[int, int], edo: int) -> int:
    if not isinstance(edo, int) or isinstance(edo, bool) or edo < 1:
        raise ValueError("edo must be a positive integer.")
    low, high = register
    normalized_pc = pitch_pc % edo
    candidates = tuple(
        pitch for pitch in range(low, high + 1) if pitch % edo == normalized_pc
    )
    if not candidates:
        raise ValueError(
            f"register {register} contains no pitch with class {normalized_pc} "
            f"in {edo}-EDO."
        )
    return candidates[0]


def _nearest_pitch(
    prev_pitch: Optional[int],
    pitch_classes: Iterable[int],
    register: tuple[int, int],
    edo: int,
) -> int:
    pcs = tuple(pitch_classes)
    candidates = [pitch for pitch in range(register[0], register[1] + 1)
                  if pitch % edo in pcs]
    if not candidates:
        return _fit_pitch_to_register(pcs[0], register, edo)
    if prev_pitch is None:
        return min(candidates)
    return min(candidates, key=lambda pitch: (abs(pitch - prev_pitch), pitch))


def _head_pitch_class(state: BeatState, vocabularies: Vocabularies, edo: int) -> int:
    chord = _chord_token(state, vocabularies)
    major_seventh = round(11 * edo / 12)
    minor_seventh = round(10 * edo / 12)
    diminished_seventh = round(9 * edo / 12)
    seventh_interval = {
        "maj": major_seventh,
        "maj7": major_seventh,
        "maj9": major_seventh,
        "6": major_seventh,
        "69": major_seventh,
        "dim": diminished_seventh,
        "dim7": diminished_seventh,
    }.get(chord.quality, minor_seventh)
    if chord.quality.startswith("sus4"):
        third = 5
    elif is_minorish(chord.quality) or chord.quality.startswith("dim"):
        third = 3
    else:
        third = 4
    diminished = chord.quality in ("dim", "dim7", "m7b5")
    intervals = {
        "root": 0,
        "third": round(third * edo / 12),
        "fifth": round(6 * edo / 12) if diminished else get_fifth_steps(edo),
        "seventh": seventh_interval,
        "upper_approach": 1,
        "lower_approach": -1,
        "extension": round(2 * edo / 12),
        "rest": 0,
    }
    head = _head_label(state, vocabularies)
    interval = intervals.get(head, 0)
    return pc(chord.root_pc + interval, edo)


def _clamp_leap(
    prev_pitch: Optional[int],
    next_pitch: int,
    max_leap: int,
    *,
    edo: int,
    register: tuple[int, int],
    fallback_pitch_classes: Iterable[int] = (),
) -> int:
    if prev_pitch is None:
        return next_pitch
    if abs(next_pitch - prev_pitch) <= max_leap:
        return next_pitch
    pitch_class = next_pitch % edo
    compatible = tuple(
        pitch
        for pitch in range(register[0], register[1] + 1)
        if pitch % edo == pitch_class and abs(pitch - prev_pitch) <= max_leap
    )
    if compatible:
        return min(compatible, key=lambda pitch: (abs(pitch - prev_pitch), pitch))
    # If the requested head cannot fit, prefer a nearby chord tone. Repeating
    # the previous note is the last resort; never jump outside the configured cap.
    fallback_pcs = tuple(fallback_pitch_classes)
    alternatives = tuple(
        pitch for pitch in range(register[0], register[1] + 1)
        if pitch % edo in fallback_pcs and abs(pitch - prev_pitch) <= max_leap
    )
    if alternatives:
        return min(alternatives, key=lambda pitch: (abs(pitch - prev_pitch), abs(pitch - next_pitch), pitch))
    return prev_pitch


def _append_event(
    events: list[NoteEvent],
    *,
    ton: int,
    duration: int,
    pitch: int,
    velocity: float,
    expression: float,
    track: str,
) -> None:
    events.append(
        NoteEvent(
            ton=ton,
            toff=ton + duration,
            h=pitch,
            v=velocity,
            e=(expression,),
            track=track,
        )
    )


def _cleanup_events(events: Sequence[NoteEvent]) -> Tuple[NoteEvent, ...]:
    by_track = sorted(
        events, key=lambda event: (event.track, event.h, event.ton, event.toff)
    )
    cleaned: list[NoteEvent] = []
    last_by_voice: dict[tuple[str, int], NoteEvent] = {}
    for event in by_track:
        key = (event.track, event.h)
        previous = last_by_voice.get(key)
        if previous is not None and event.ton < previous.toff:
            if event.ton <= previous.ton:
                continue
            cleaned[-1] = NoteEvent(
                ton=previous.ton,
                toff=event.ton,
                h=previous.h,
                v=previous.v,
                e=previous.e,
                track=previous.track,
            )
            last_by_voice[key] = cleaned[-1]
        cleaned.append(event)
        last_by_voice[key] = event
    return tuple(
        sorted(cleaned, key=lambda event: (event.ton, event.track, event.h, event.toff))
    )


def gen_bass(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: BassDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[BassDecoderState]:
    """Pure per-beat bass generator (REQ-11)."""
    key = key.next_key()
    tension = _tension_level(state, vocabularies)
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    if not _plays_beat(key, decode_config, window, _meter_beats(state, vocabularies),
                       decode_config.bass_density, strong=strong, track="bass",
                       beat_in_bar=state.beat_in_bar):
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)

    chord = _chord_token(state, vocabularies)
    role = _role_label(state, vocabularies)
    pitch_pc = chord.root_pc if role != "prep" else pc(chord.root_pc - 1, edo)
    prev_pitch = decoder_state.prev_pitch
    pitch = _nearest_pitch(
        prev_pitch,
        (pitch_pc, pc(chord.root_pc + get_fifth_steps(edo), edo)),
        decode_config.bass_register,
        edo,
    )
    if state.boundary_lvl > 0:
        pitch = _fit_pitch_to_register(chord.root_pc, decode_config.bass_register, edo)
    ton = window.beat_index * ticks_per_beat
    duration = ticks_per_beat if role != "change" else ticks_per_beat // 2
    velocity = _unit_to_velocity(tension, decode_config)
    expression = _unit_to_expression(tension, decode_config)
    low, high = decode_config.bass_register
    scale = _key_scale(state, vocabularies, edo)
    groove = _groove_token(state, vocabularies)
    onsets = _groove_onsets(groove, decode_config.subbeats_per_beat, ticks_per_beat)
    next_root = (None if window.next_state is None
                 else _chord_token(window.next_state, vocabularies).root_pc)
    arrival = (state.beat_in_bar == 0 or window.prev_state is None
               or _chord_token(window.prev_state, vocabularies).root_pc != chord.root_pc)
    approach: Optional[Tuple[int, int]] = None
    if groove.family == "swing":
        # Walking bass, one note per beat: root on arrival, a scale step into the
        # next root just before it, other chord tones in between.
        duration = ticks_per_beat
        if arrival:
            pitch = _nearest_pitch(prev_pitch, (chord.root_pc,), (low, high), edo)
        elif next_root is not None and next_root != chord.root_pc:
            target = _nearest_pitch(prev_pitch, (next_root,), (low, high), edo)
            sides = (1, -1) if prev_pitch is not None and prev_pitch > target else (-1, 1)
            steps = [min(max(_scale_step(target, side, scale, edo), low), high) for side in sides]
            pitch = next((step for step in steps if step != prev_pitch), steps[0])
        elif prev_pitch is not None:
            tones = tuple(t for t in chord_pitch_classes(chord.root_pc, chord.quality, edo)
                          if t != pc(prev_pitch, edo))
            pitch = _nearest_pitch(prev_pitch, tones or (chord.root_pc,), (low, high), edo)
    elif next_root is not None and next_root != chord.root_pc and len(onsets) > 1:
        # Pickup on the last groove onset: a scale step into the next root.
        target = _nearest_pitch(pitch, (next_root,), (low, high), edo)
        approach_pitch = _scale_step(target, -1 if target > pitch else 1, scale, edo)
        approach = (onsets[-1], min(max(approach_pitch, low), high))
        duration = min(duration, onsets[-1])
    events: list[NoteEvent] = []
    _append_event(
        events, ton=ton, duration=duration, pitch=pitch,
        velocity=velocity, expression=expression, track="bass",
    )
    if approach is not None:
        _append_event(
            events, ton=ton + approach[0], duration=ticks_per_beat - approach[0],
            pitch=approach[1], velocity=velocity, expression=expression, track="bass",
        )
    return TrackStepResult(
        events=tuple(events),
        decoder_state=BassDecoderState(prev_pitch=pitch),
        key=key,
    )


def generate_bass_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path bass track, composed from `gen_bass` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=BassDecoderState(),
        generator=gen_bass,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=edo,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def gen_comping(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: CompingDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[CompingDecoderState]:
    """Pure per-beat comping generator (REQ-11)."""
    # The key advances once per beat plus once per optional groove onset.
    key = key.next_key()
    if decode_config.comping_density <= 0.0:
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)

    groove = _groove_token(state, vocabularies)
    onsets = _groove_onsets(groove, decode_config.subbeats_per_beat, ticks_per_beat)
    tension = _tension_level(state, vocabularies)
    chord = _chord_token(state, vocabularies)
    pitch_classes = tuple(sorted(chord_pitch_classes(chord.root_pc, chord.quality, edo)))
    voice_count = max(
        decode_config.min_comping_voices,
        min(decode_config.max_comping_voices, len(pitch_classes)),
    )
    if state.boundary_lvl > 0:
        voice_count = decode_config.max_comping_voices

    previous_voicing = decoder_state.previous_voicing
    voices: list[int] = []
    for voice_idx in range(voice_count):
        target_pc = pitch_classes[voice_idx % len(pitch_classes)]
        prev_pitch = (
            None
            if voice_idx >= len(previous_voicing)
            else previous_voicing[voice_idx]
        )
        voices.append(
            _nearest_pitch(prev_pitch, (target_pc,), decode_config.comping_register, edo)
        )
    next_voicing = tuple(sorted(voices))

    # Always sound on strong beats and chord changes; every other onset is a
    # seeded draw against comping_density.
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    chord_changed = window.prev_state is None or window.prev_state.chord_id != state.chord_id
    events: list[NoteEvent] = []
    for slot, offset in enumerate(onsets):
        if not (slot == 0 and (strong or chord_changed)):
            unit, key = _activation_unit(key, decode_config, window, slot + 1)
            if unit >= decode_config.comping_density:
                continue
        ton = (window.beat_index * ticks_per_beat) + offset
        for pitch in next_voicing:
            _append_event(
                events,
                ton=ton,
                duration=ticks_per_beat // 2,
                pitch=pitch,
                velocity=_unit_to_velocity(tension, decode_config),
                expression=_unit_to_expression(tension, decode_config),
                track="comping",
            )
    return TrackStepResult(
        events=tuple(events),
        decoder_state=CompingDecoderState(previous_voicing=next_voicing),
        key=key,
    )


def generate_comping_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path comping track, composed from `gen_comping` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=CompingDecoderState(),
        generator=gen_comping,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=edo,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def _lead_walk(
    state: BeatState,
    window: BeatWindow,
    pitch: int,
    count: int,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int,
) -> list[int]:
    """``count`` scale steps from ``pitch`` toward the next beat's head (turning at it)."""
    if window.next_state is None or count <= 0:
        return []
    low, high = decode_config.lead_register
    target = _nearest_pitch(
        pitch, (_head_pitch_class(window.next_state, vocabularies, edo),), (low, high), edo
    )
    scale = _key_scale(state, vocabularies, edo)
    notes: list[int] = []
    current = pitch
    for _ in range(count):
        direction = 1 if target > current or (target == current and current < high) else -1
        step = _scale_step(current, direction, scale, edo)
        if not low <= step <= high:
            step = _scale_step(current, -direction, scale, edo)
        notes.append(step)
        current = step
    return notes


def gen_lead(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: LeadDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[LeadDecoderState]:
    """Pure per-beat lead generator (REQ-11)."""
    key = key.next_key()
    tension = _tension_level(state, vocabularies)
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    beats_per_bar = _meter_beats(state, vocabularies)
    if not _plays_beat(key, decode_config, window, beats_per_bar, decode_config.lead_density,
                       strong=strong, track="lead", beat_in_bar=state.beat_in_bar):
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)
    head = _head_label(state, vocabularies)
    if head == "rest" and state.boundary_lvl == 0:
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)

    prev_pitch = decoder_state.prev_pitch
    head_pc = _head_pitch_class(state, vocabularies, edo)
    # Start near the register center so descending motion has room as well.
    anchor = prev_pitch if prev_pitch is not None else sum(decode_config.lead_register) // 2
    pitch = _nearest_pitch(anchor, (head_pc,), decode_config.lead_register, edo)
    chord = _chord_token(state, vocabularies)
    pitch = _clamp_leap(
        prev_pitch,
        pitch,
        decode_config.max_lead_leap_steps,
        edo=edo,
        register=decode_config.lead_register,
        fallback_pitch_classes=chord_pitch_classes(chord.root_pc, chord.quality, edo),
    )
    ton = window.beat_index * ticks_per_beat
    duration = ticks_per_beat if state.boundary_lvl > 0 else ticks_per_beat // 2
    velocity = _unit_to_velocity(tension, decode_config)
    expression = _unit_to_expression(tension, decode_config)
    onsets = _groove_onsets(
        _groove_token(state, vocabularies), decode_config.subbeats_per_beat, ticks_per_beat
    )
    # Motif: which groove onsets after the head carry a note. Drawn per phrase,
    # so every bar of the phrase repeats the rhythm (0-3 extra notes per beat).
    slots = [
        slot for slot in range(1, len(onsets))
        if _phrase_unit(key, decode_config, window, beats_per_bar,
                        f"lead.{state.beat_in_bar}.{slot}") < 0.6 * decode_config.lead_density
    ]
    walk = _lead_walk(state, window, pitch, len(slots), decode_config, vocabularies, edo)
    starts = [0] + [onsets[slot] for slot in slots[:len(walk)]]
    pitches = [pitch] + walk
    if walk:
        duration = starts[1]
    events: list[NoteEvent] = []
    for index, (start, note) in enumerate(zip(starts, pitches)):
        end = starts[index + 1] if index + 1 < len(starts) else (
            duration if index == 0 else ticks_per_beat)
        _append_event(
            events, ton=ton + start, duration=end - start, pitch=note,
            velocity=velocity, expression=expression, track="lead",
        )
    return TrackStepResult(
        events=tuple(events), decoder_state=LeadDecoderState(prev_pitch=pitch), key=key
    )


def generate_lead_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path lead track, composed from `gen_lead` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=LeadDecoderState(),
        generator=gen_lead,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=edo,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def gen_drums(
    state: BeatState,
    window: BeatWindow,
    *,
    decoder_state: DrumDecoderState,
    key: RNGKey,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
) -> TrackStepResult[DrumDecoderState]:
    """Pure per-beat drum generator (REQ-11). `edo` is accepted (unused) only
    to satisfy the shared `TrackGenerator` call signature -- drum pitches are
    fixed MIDI numbers, not EDO-relative."""
    del edo
    key = key.next_key()
    tension = _tension_level(state, vocabularies)
    strong = state.beat_in_bar in _strong_beats(state, vocabularies)
    beats_per_bar = _meter_beats(state, vocabularies)
    phrase_beats = PHRASE_BARS * beats_per_bar
    fill = window.next_state is not None and (window.beat_index + 1) % phrase_beats == 0
    if not _plays_beat(key, decode_config, window, beats_per_bar, decode_config.drum_density,
                       strong=strong or fill, track="drums", beat_in_bar=state.beat_in_bar):
        return TrackStepResult(events=(), decoder_state=decoder_state, key=key)

    step_ticks = ticks_per_beat // decode_config.subbeats_per_beat
    onsets = _groove_onsets(
        _groove_token(state, vocabularies), decode_config.subbeats_per_beat, ticks_per_beat
    )
    # Phrases are every PHRASE_BARS bars by position: the planner marks every
    # downbeat as a boundary, so boundary_lvl cannot place crashes or fills.
    # Crash opens a phrase, a tom fill closes it, an open hat closes each bar.
    # Hats and an off-beat kick are drawn per phrase, so each phrase keeps one
    # bar pattern and the next phrase may change it.
    phrase_start = window.beat_index % phrase_beats == 0
    bar_end = state.beat_in_bar == beats_per_bar - 1
    velocity = _unit_to_velocity(tension, decode_config)
    expression = _unit_to_expression(tension, decode_config)
    events: list[NoteEvent] = []
    for slot, offset in enumerate(onsets):
        if slot == 0:
            pitches = [DRUM_PITCHES["kick"] if strong or state.boundary_lvl > 1 else DRUM_PITCHES["snare"]]
            if phrase_start:
                pitches.append(DRUM_PITCHES["crash"])
        elif fill:
            # Descending toms ending on the low tom at the last onset.
            toms = ("tom_high", "tom_mid", "tom_low")
            pitches = [DRUM_PITCHES[toms[max(0, len(toms) - (len(onsets) - slot))]]]
        else:
            pattern = f"drums.{state.beat_in_bar}.{slot}"
            last_slot = slot == len(onsets) - 1
            pitches = []
            if _phrase_unit(key, decode_config, window, beats_per_bar, pattern) < decode_config.drum_density:
                pitches.append(DRUM_PITCHES["hat_open" if bar_end and last_slot else "hat_closed"])
            if (not strong and last_slot and _phrase_unit(
                    key, decode_config, window, beats_per_bar, f"{pattern}.kick")
                    < 0.3 * decode_config.drum_density):
                pitches.append(DRUM_PITCHES["kick"])
        for pitch in pitches:
            _append_event(
                events,
                ton=(window.beat_index * ticks_per_beat) + offset,
                duration=max(step_ticks // 2, 1),
                pitch=pitch,
                velocity=velocity,
                expression=expression,
                track="drums",
            )
    return TrackStepResult(events=tuple(events), decoder_state=decoder_state, key=key)


def generate_drum_events(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Whole-path drum track, composed from `gen_drums` via `_run_track`."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    windows = _build_windows(states)
    events, next_key, _ = _run_track(
        states,
        windows,
        key=key,
        initial_decoder_state=DrumDecoderState(),
        generator=gen_drums,
        decode_config=resolved_decode,
        vocabularies=vocabularies,
        edo=12,
        ticks_per_beat=ticks_per_beat,
    )
    return _cleanup_events(events), next_key


def decode_path_to_score(
    path: Sequence[BeatState],
    *,
    key: RNGKey,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    tempo_bpm: float = 120.0,
    include_terminal_state: bool = False,
) -> tuple[Score, RNGKey]:
    """Decode a BeatState path into a multi-track symbolic score."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    validate_vocabulary_compatibility(vocabularies, edo)
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    track_keys, next_key = allocate_named_keys(
        key, ("decoder.comping", "decoder.bass", "decoder.lead", "decoder.drums")
    )
    comping, _ = generate_comping_events(
                states,
                key=track_keys["decoder.comping"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
    bass, _ = generate_bass_events(
                states,
                key=track_keys["decoder.bass"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
    lead, _ = generate_lead_events(
                states,
                key=track_keys["decoder.lead"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
    drums, _ = generate_drum_events(
                states,
                key=track_keys["decoder.drums"],
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
    events = list(comping) + list(bass) + list(lead) + list(drums)
    _logger.info(f"Decoded {len(events)} note events ({len(states)} beats)")
    meter_label = vocabularies.meters.token_for_id(states[0].meter_id).label if states else "4/4"
    numerator, denominator = (int(part) for part in meter_label.split("/"))
    return Score(
        note_events=_cleanup_events(events),
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=tempo_bpm,
        time_signature=(numerator, denominator),
    ), next_key
