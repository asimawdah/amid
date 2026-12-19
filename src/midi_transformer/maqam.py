"""Western scales and Arabic maqam pitch collections.

Intervals and tonic positions use quarter-tone units (24 steps per octave).
The profiles are octave pitch-collection approximations. In real maqam
performance, ajnas, melodic direction, modulation and regional intonation
can make the active notes differ from a fixed seven-note scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor


# Quarter-tone steps from C. Even values are equal-tempered semitones.
TONIC_TO_QUARTER_TONE = {
    "C": 0, "B#": 0, "C_HALF_SHARP": 1,
    "C#": 2, "DB": 2, "D_HALF_FLAT": 3,
    "D": 4, "C_DOUBLE_SHARP": 4, "D_HALF_SHARP": 5,
    "D#": 6, "EB": 6, "E_HALF_FLAT": 7,
    "E": 8, "FB": 8, "E_HALF_SHARP": 9,
    "F": 10, "E#": 10, "F_HALF_SHARP": 11,
    "F#": 12, "GB": 12, "G_HALF_FLAT": 11,
    "G": 14, "F_DOUBLE_SHARP": 14, "G_HALF_SHARP": 15,
    "G#": 16, "AB": 16, "A_HALF_FLAT": 15,
    "A": 18, "G_DOUBLE_SHARP": 18, "A_HALF_SHARP": 19,
    "A#": 20, "BB": 20, "B_HALF_FLAT": 21,
    "B": 22, "CB": 22, "B_HALF_SHARP": 23,
}


def normalize_tonic(tonic: str) -> str:
    """Normalize common note names, flats, sharps and quarter-tone spellings."""
    value = tonic.strip().upper().replace("♯", "#").replace("♭", "B")
    value = value.replace(" ", "_").replace("-", "_")
    aliases = {
        "C+": "C_HALF_SHARP", "C_HALF_SHARP": "C_HALF_SHARP",
        "D_": "D_HALF_FLAT", "D_HALF_FLAT": "D_HALF_FLAT",
        "D+": "D_HALF_SHARP", "D_HALF_SHARP": "D_HALF_SHARP",
        "E_": "E_HALF_FLAT", "E_HALF_FLAT": "E_HALF_FLAT",
        "E+": "E_HALF_SHARP", "E_HALF_SHARP": "E_HALF_SHARP",
        "F+": "F_HALF_SHARP", "F_HALF_SHARP": "F_HALF_SHARP",
        "G_": "G_HALF_FLAT", "G_HALF_FLAT": "G_HALF_FLAT",
        "G+": "G_HALF_SHARP", "G_HALF_SHARP": "G_HALF_SHARP",
        "A_": "A_HALF_FLAT", "A_HALF_FLAT": "A_HALF_FLAT",
        "A+": "A_HALF_SHARP", "A_HALF_SHARP": "A_HALF_SHARP",
        "B_": "B_HALF_FLAT", "B_HALF_FLAT": "B_HALF_FLAT",
        "B+": "B_HALF_SHARP", "B_HALF_SHARP": "B_HALF_SHARP",
    }
    normalized = aliases.get(value, value)
    if normalized not in TONIC_TO_QUARTER_TONE:
        choices = "C, C#, Db, D, D#, Eb, E, F, F#, G, A, Bb, B, E-half-flat, B-half-flat"
        raise ValueError(f"Unknown tonic '{tonic}'. Use one of: {choices}.")
    return normalized


@dataclass(frozen=True)
class ScaleProfile:
    name: str
    intervals_quarter_tones: tuple[int, ...]
    description: str
    family: str = "arabic"

    @property
    def intervals_semitones(self) -> tuple[float, ...]:
        return tuple(step / 2 for step in self.intervals_quarter_tones)


# These are useful general-purpose pitch collections, not a full taxonomy of
# all regional maqamat or a substitute for jins-aware melodic analysis.
SCALES: dict[str, ScaleProfile] = {
    "rast": ScaleProfile("Rast", (0, 4, 7, 10, 14, 18, 21), "Neutral third and neutral seventh."),
    "bayati": ScaleProfile("Bayati", (0, 3, 6, 10, 14, 16, 20), "Bayati-family quarter-tone second."),
    "hijaz": ScaleProfile("Hijaz", (0, 3, 8, 10, 14, 16, 20), "Hijaz-family augmented second."),
    "nahawand": ScaleProfile("Nahawand", (0, 4, 6, 10, 14, 16, 20), "Minor-family pitch collection."),
    "kurd": ScaleProfile("Kurd", (0, 2, 6, 10, 14, 16, 20), "Kurd-family semitone second."),
    "ajam": ScaleProfile("Ajam", (0, 4, 8, 10, 14, 18, 22), "Major-family pitch collection."),
    "saba": ScaleProfile("Saba", (0, 3, 6, 8, 14, 16, 20), "Saba-family pitch collection."),
    "sikah": ScaleProfile("Sikah", (0, 3, 6, 10, 14, 17, 20), "Sikah-family quarter-tone collection."),
    "huzam": ScaleProfile("Huzam", (0, 3, 6, 10, 14, 17, 20), "Huzam-family collection; tonic may be quarter-tone."),
    "jiharkah": ScaleProfile("Jiharkah", (0, 4, 8, 10, 14, 18, 20), "Jiharkah-family collection."),
    "nikriz": ScaleProfile("Nikriz", (0, 4, 8, 12, 14, 16, 20), "Nikriz-family augmented collection."),
    "nawa_athar": ScaleProfile("Nawa Athar", (0, 4, 6, 10, 12, 16, 20), "Nawa Athar-family collection."),
    "lami": ScaleProfile("Lami", (0, 4, 7, 10, 14, 17, 20), "Lami-family collection."),
    "major": ScaleProfile("Major", (0, 4, 8, 10, 14, 18, 22), "Major / Ionian.", "western"),
    "minor": ScaleProfile("Minor", (0, 4, 6, 10, 14, 16, 20), "Natural minor / Aeolian.", "western"),
    "harmonic_minor": ScaleProfile("Harmonic minor", (0, 4, 6, 10, 14, 16, 22), "Harmonic minor.", "western"),
    "melodic_minor": ScaleProfile("Melodic minor", (0, 4, 6, 10, 14, 18, 22), "Ascending melodic minor.", "western"),
}


@dataclass(frozen=True)
class TunedPitch:
    """MIDI note number with a pitch-wheel offset from that note."""

    midi_note: int
    pitch_bend: int
    target_pitch: float


def get_scale(name: str) -> ScaleProfile:
    """Return a supported scale profile, case-insensitively."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return SCALES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(SCALES))
        raise ValueError(f"Unknown scale '{name}'. Supported scales: {supported}.") from exc


def snap_pitch_to_scale(
    midi_pitch: float,
    *,
    scale_name: str,
    tonic: str,
    bend_range_semitones: float = 2.0,
) -> TunedPitch:
    """Move a MIDI pitch to the nearest scale tone while retaining quarter-tones."""
    if not 0 <= midi_pitch <= 127:
        raise ValueError("MIDI pitch must be between 0 and 127.")
    if not 0 < bend_range_semitones <= 24:
        raise ValueError("Pitch-bend range must be greater than zero and at most 24.")

    profile = get_scale(scale_name)
    tonic_qt = TONIC_TO_QUARTER_TONE[normalize_tonic(tonic)]
    target_qt = min(
        (
            octave * 24 + tonic_qt + interval
            for octave in range(11)
            for interval in profile.intervals_quarter_tones
            if 0 <= octave * 24 + tonic_qt + interval <= 254
        ),
        key=lambda candidate: (abs(candidate / 2 - midi_pitch), candidate),
    )
    target = target_qt / 2
    midi_note = min(127, max(0, floor(target + 0.5)))
    offset = target - midi_note
    pitch_bend = round((offset / bend_range_semitones) * 8192)
    pitch_bend = min(8191, max(-8192, pitch_bend))
    return TunedPitch(midi_note=midi_note, pitch_bend=pitch_bend, target_pitch=target)
