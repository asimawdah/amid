"""Arabic maqam and Western scale definitions with quarter-tone precision.

Intervals are stored in quarter-tone steps (two steps per semitone). These
profiles are practical starting templates, not a complete theory model:
maqamat can change by direction, jins, melodic context, and local tradition.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor


TONIC_TO_SEMITONE = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7,
    "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
}


@dataclass(frozen=True)
class ScaleProfile:
    name: str
    intervals_quarter_tones: tuple[int, ...]
    description: str

    @property
    def intervals_semitones(self) -> tuple[float, ...]:
        return tuple(step / 2 for step in self.intervals_quarter_tones)


SCALES: dict[str, ScaleProfile] = {
    "rast": ScaleProfile("Rast", (0, 4, 7, 10, 14, 18, 21), "Rast with neutral third and neutral seventh."),
    "bayati": ScaleProfile("Bayati", (0, 3, 6, 10, 14, 16, 20), "Bayati with a quarter-tone second."),
    "hijaz": ScaleProfile("Hijaz", (0, 3, 8, 10, 14, 16, 20), "Hijaz with a quarter-tone second and augmented second."),
    "nahawand": ScaleProfile("Nahawand", (0, 4, 6, 10, 14, 16, 20), "Nahawand (minor-family pitch collection)."),
    "kurd": ScaleProfile("Kurd", (0, 2, 6, 10, 14, 16, 20), "Kurd with a semitone second."),
    "ajam": ScaleProfile("Ajam", (0, 4, 8, 10, 14, 18, 22), "Ajam (major-family pitch collection)."),
    "saba": ScaleProfile("Saba", (0, 3, 6, 8, 14, 16, 20), "Saba simplified octave collection."),
    "sikah": ScaleProfile("Sikah", (0, 3, 6, 10, 14, 17, 20), "Sikah-family quarter-tone collection."),
    "major": ScaleProfile("Major", (0, 4, 8, 10, 14, 18, 22), "Major / Ionian."),
    "minor": ScaleProfile("Minor", (0, 4, 6, 10, 14, 16, 20), "Natural minor / Aeolian."),
    "harmonic_minor": ScaleProfile("Harmonic minor", (0, 4, 6, 10, 14, 16, 22), "Harmonic minor."),
    "melodic_minor": ScaleProfile("Melodic minor", (0, 4, 6, 10, 14, 18, 22), "Ascending melodic minor."),
}


def normalize_tonic(tonic: str) -> str:
    """Normalize a tonic name and validate it against common note spellings."""
    normalized = tonic.strip().upper().replace("♯", "#").replace("♭", "B")
    if normalized not in TONIC_TO_SEMITONE:
        choices = "C, C#, Db, D, D#, Eb, E, F, F#, Gb, G, G#, Ab, A, A#, Bb, B"
        raise ValueError(f"Unknown tonic '{tonic}'. Use one of: {choices}.")
    return normalized


def get_scale(name: str) -> ScaleProfile:
    """Return a supported scale profile, case-insensitively."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return SCALES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(SCALES))
        raise ValueError(f"Unknown scale '{name}'. Supported scales: {supported}.") from exc


@dataclass(frozen=True)
class TunedPitch:
    """MIDI note number plus a pitch-wheel offset from that note."""

    midi_note: int
    pitch_bend: int
    target_pitch: float


def snap_pitch_to_scale(
    midi_pitch: float,
    *,
    scale_name: str,
    tonic: str,
    bend_range_semitones: float = 2.0,
) -> TunedPitch:
    """Move a MIDI pitch to the nearest scale tone, retaining microtones.

    The returned pitch-wheel value assumes the MIDI channel is configured for
    bend_range_semitones (the writer configures this with MIDI RPN messages).
    """
    if not 0 <= midi_pitch <= 127:
        raise ValueError("MIDI pitch must be between 0 and 127.")
    if bend_range_semitones <= 0:
        raise ValueError("Pitch-bend range must be greater than zero.")

    profile = get_scale(scale_name)
    tonic_pc = TONIC_TO_SEMITONE[normalize_tonic(tonic)]
    candidates = [
        octave * 12 + tonic_pc + interval
        for octave in range(11)
        for interval in profile.intervals_semitones
        if 0 <= octave * 12 + tonic_pc + interval <= 127
    ]
    target = min(candidates, key=lambda candidate: (abs(candidate - midi_pitch), candidate))
    midi_note = min(127, max(0, floor(target + 0.5)))
    offset = target - midi_note
    pitch_bend = round((offset / bend_range_semitones) * 8192)
    pitch_bend = min(8191, max(-8192, pitch_bend))

    return TunedPitch(midi_note=midi_note, pitch_bend=pitch_bend, target_pitch=target)
