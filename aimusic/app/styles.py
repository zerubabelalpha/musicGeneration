"""Style defaults for `generate`: named presets, or a style sampled from the seed.

A style is a dict of CLI defaults (groove, tempo, densities, GM programs);
explicit command-line flags always override it.
"""

from __future__ import annotations

from typing import Any

from aimusic.core.rng import RNGKey, choice, random_unit
from aimusic.core.vocab import DEFAULT_GROOVE_FAMILIES

# Track order of a style's GM programs, as the CLI and UI expose them.
STYLE_TRACKS = ("bass", "comping", "lead")

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "pop": dict(groove_family="straight", tempo_bpm=110.0, drum_density=0.8, bass_density=0.7,
                comping_density=0.6, lead_density=0.5,
                track_program=[("bass", 34), ("comping", 0), ("lead", 80)]),
    "rock": dict(groove_family="straight", tempo_bpm=130.0, drum_density=0.9, bass_density=0.8,
                 comping_density=0.5, lead_density=0.4,
                 track_program=[("bass", 34), ("comping", 29), ("lead", 30)]),
    "funk": dict(groove_family="syncopated", tempo_bpm=105.0, drum_density=0.9, bass_density=0.85,
                 comping_density=0.6, lead_density=0.4,
                 track_program=[("bass", 36), ("comping", 27), ("lead", 61)]),
    "jazz": dict(groove_family="swing", tempo_bpm=140.0, drum_density=0.6, bass_density=0.9,
                 comping_density=0.45, lead_density=0.55,
                 track_program=[("bass", 32), ("comping", 0), ("lead", 65)]),
    "ambient": dict(groove_family="straight", tempo_bpm=80.0, drum_density=0.2, bass_density=0.4,
                    comping_density=0.8, lead_density=0.3,
                    track_program=[("bass", 38), ("comping", 89), ("lead", 88)]),
}

# General MIDI programs (0-based) suited to each symbolic track's role.
PROGRAM_POOLS: dict[str, tuple[int, ...]] = {
    "bass": tuple(range(32, 40)),                               # acoustic .. synth bass
    "comping": (0, 1, 2, 4, 5, 6, 16, 17, 19, 24, 25, 26, 27, 28, 29,  # keys, organs, guitars
                48, 49, 88, 89, 90, 92, 95),                    # strings, pads
    "lead": (11, 30, 40, 56, 57, 60, 64, 65, 66, 68, 71, 73,    # mallets, guitar, strings, winds
             80, 81, 82, 84, 85, 87),                           # synth leads
}
TEMPO_RANGE = (70.0, 165.0)
# Mostly 4/4, often 3/4, sometimes 5/4.
METER_WEIGHTS = ("4/4",) * 5 + ("3/4",) * 2 + ("5/4",)
DENSITY_RANGES = {
    "drum_density": (0.2, 0.95),
    "bass_density": (0.45, 0.95),
    "comping_density": (0.3, 0.85),
    "lead_density": (0.3, 0.75),
}


def _uniform(key: RNGKey, low: float, high: float) -> tuple[float, RNGKey]:
    unit, key = random_unit(key)
    return low + (high - low) * unit, key


def sample_style(seed: int) -> dict[str, Any]:
    """Draw a style from the seed: same seed, same style; no fixed preset list."""
    key = RNGKey(seed=seed).derive("style")
    groove, key = choice(key, DEFAULT_GROOVE_FAMILIES)
    tempo, key = _uniform(key, *TEMPO_RANGE)
    style: dict[str, Any] = {"groove_family": groove, "tempo_bpm": float(round(tempo))}
    for name, (low, high) in DENSITY_RANGES.items():
        value, key = _uniform(key, low, high)
        style[name] = round(value, 2)
    programs = []
    for track, pool in PROGRAM_POOLS.items():
        program, key = choice(key, pool)
        programs.append((track, program))
    style["track_program"] = programs
    style["meter"], key = choice(key, METER_WEIGHTS)
    return style


def resolve_style(name: str | None, seed: int) -> dict[str, Any]:
    """Defaults for ``--style``: "auto" samples from the seed, "none" adds nothing."""
    if name is None or name == "none":
        return {}
    if name == "auto":
        return sample_style(seed)
    return STYLE_PRESETS[name]
