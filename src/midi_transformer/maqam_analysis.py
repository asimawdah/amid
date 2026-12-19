"""Heuristic maqam/key ranking from a polyphonic MIDI transcription.

This is a ranking aid, not a trained maqam-recognition model. The score
compares duration-weighted quarter-tone pitch classes with scale templates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from midi_transformer.maqam import SCALES


PITCH_CLASS_NAMES = (
    "C", "C half-sharp", "C#", "D half-flat",
    "D", "D half-sharp", "D#", "E half-flat",
    "E", "E half-sharp", "F", "F half-sharp",
    "F#", "G half-flat", "G", "G half-sharp",
    "G#", "A half-flat", "A", "A half-sharp",
    "A#", "B half-flat", "B", "B half-sharp",
)


@dataclass(frozen=True)
class MaqamCandidate:
    name: str
    tonic: str
    score: float
    family: str
    notes_analyzed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _midi_pitch_distribution(midi_data: Any, bend_range_semitones: float = 2.0):
    """Integrate each note across its actual pitch-bend curve.

    MIDI pitch bend is stateful: a bend remains active until another bend
    event arrives. Averaging all bend values in a note erases glissandi and
    can invent a pitch that was never played.
    """
    histogram = [0.0] * 24
    count = 0

    for instrument in getattr(midi_data, "instruments", []):
        if getattr(instrument, "is_drum", False):
            continue
        bends = sorted(
            getattr(instrument, "pitch_bends", []),
            key=lambda bend: float(bend.time),
        )
        bend_times = [float(bend.time) for bend in bends]

        for note in getattr(instrument, "notes", []):
            start = float(note.start)
            end = float(note.end)
            if end <= start:
                continue

            # The most recent bend before note start is still active.
            bend_index = 0
            current_bend = 0.0
            while bend_index < len(bends) and bend_times[bend_index] <= start:
                current_bend = float(bends[bend_index].pitch)
                bend_index += 1

            boundaries = [start]
            while bend_index < len(bends) and bend_times[bend_index] < end:
                event_time = bend_times[bend_index]
                if event_time > boundaries[-1]:
                    boundaries.append(event_time)
                bend_index += 1
            boundaries.append(end)

            # Rewind to the first bend event strictly after note start.
            first_event = 0
            while first_event < len(bends) and bend_times[first_event] <= start:
                first_event += 1
            event_index = first_event
            current_bend = (
                float(bends[first_event - 1].pitch)
                if first_event > 0 else 0.0
            )

            velocity_weight = max(1, int(note.velocity)) / 127.0
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                while event_index < len(bends) and bend_times[event_index] <= left:
                    current_bend = float(bends[event_index].pitch)
                    event_index += 1
                interval_duration = max(0.0, right - left)
                if interval_duration <= 0:
                    continue
                pitch = (
                    float(note.pitch)
                    + current_bend * bend_range_semitones / 8192.0
                )
                pitch_class = round(pitch * 2) % 24
                histogram[pitch_class] += interval_duration * velocity_weight
            count += 1

    return histogram, count

def analyze_midi_data(
    midi_data: Any,
    *,
    top_n: int = 5,
    bend_range_semitones: float = 2.0,
) -> list[MaqamCandidate]:
    """Rank supported scale/maqam and quarter-tone tonic combinations."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if bend_range_semitones <= 0:
        raise ValueError("bend_range_semitones must be greater than zero.")

    histogram, note_count = _midi_pitch_distribution(
        midi_data, bend_range_semitones=bend_range_semitones
    )
    total = sum(histogram)
    if note_count == 0 or total <= 0:
        raise ValueError("No pitched MIDI notes are available for maqam analysis.")

    ranked: list[MaqamCandidate] = []
    for scale_key, profile in SCALES.items():
        intervals = profile.intervals_quarter_tones
        for tonic_step in range(24):
            allowed = tuple((tonic_step + interval) % 24 for interval in intervals)
            matched = 0.0
            for pitch_class, weight in enumerate(histogram):
                if weight == 0:
                    continue
                distance = min(
                    min((pitch_class - tone) % 24, (tone - pitch_class) % 24)
                    for tone in allowed
                )
                # Quarter-tone neighbours receive partial credit for tuning noise.
                fit = 1.0 if distance == 0 else (0.65 if distance == 1 else 0.0)
                matched += weight * fit

            tonic_label = PITCH_CLASS_NAMES[tonic_step]
            score = matched / total
            ranked.append(
                MaqamCandidate(
                    name=profile.name,
                    tonic=tonic_label,
                    score=round(score, 4),
                    family=profile.family,
                    notes_analyzed=note_count,
                )
            )

    ranked.sort(key=lambda item: (-item.score, item.family != "arabic", item.name, item.tonic))
    return ranked[:top_n]


def detect_midi_maqam(midi_data: Any) -> MaqamCandidate:
    """Return the highest-ranked candidate."""
    return analyze_midi_data(midi_data, top_n=1)[0]
