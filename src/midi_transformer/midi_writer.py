"""MIDI writing helpers for maqam-aware microtonal note events."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import mido

from midi_transformer.maqam import snap_pitch_to_scale


DEFAULT_TEMPO = 500_000  # 120 BPM
DEFAULT_BEND_RANGE = 2.0
MELODIC_CHANNELS = tuple(channel for channel in range(16) if channel != 9)


def write_midi_with_scale(
    midi_data: Any,
    output_path: str | Path,
    *,
    scale_name: str,
    tonic: str,
    bend_range_semitones: float = DEFAULT_BEND_RANGE,
) -> Path:
    """Write a MIDI file with notes constrained to a scale, including quarter-tones.

    Each distinct pitch-wheel value is assigned its own MIDI channel. This avoids
    changing the tuning of unrelated notes that are sounding at the same time.
    """
    if not 0 < bend_range_semitones <= 24:
        raise ValueError("Pitch-bend range must be greater than 0 and at most 24 semitones.")

    groups: dict[tuple[int, int], list[tuple[int, float, float, int]]] = defaultdict(list)

    for instrument in midi_data.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            if note.end <= note.start:
                continue
            tuned = snap_pitch_to_scale(
                float(note.pitch),
                scale_name=scale_name,
                tonic=tonic,
                bend_range_semitones=bend_range_semitones,
            )
            groups[(int(instrument.program), tuned.pitch_bend)].append(
                (tuned.midi_note, float(note.start), float(note.end), int(note.velocity))
            )

    if not groups:
        raise ValueError("The transcription contains no pitched notes to write.")
    if len(groups) > len(MELODIC_CHANNELS):
        raise ValueError(
            "The transcription needs more independent pitch-bend channels than "
            "standard MIDI provides. Try a simpler instrument mix or export without "
            "maqam quantization."
        )

    bend_semitones = int(bend_range_semitones)
    bend_cents = round((bend_range_semitones - bend_semitones) * 100)
    if bend_cents == 100:
        bend_semitones += 1
        bend_cents = 0

    output = mido.MidiFile(type=1, ticks_per_beat=480)
    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage("track_name", name="Tempo", time=0))
    tempo_track.append(mido.MetaMessage("set_tempo", tempo=DEFAULT_TEMPO, time=0))
    output.tracks.append(tempo_track)

    def to_ticks(seconds: float) -> int:
        return max(0, round(mido.second2tick(seconds, output.ticks_per_beat, DEFAULT_TEMPO)))

    for channel, ((program, pitch_bend), notes) in zip(MELODIC_CHANNELS, sorted(groups.items())):
        track = mido.MidiTrack()
        output.tracks.append(track)
        track.append(
            mido.MetaMessage("track_name", name=f"Program {program} / {scale_name} {tonic}", time=0)
        )

        absolute_events: list[tuple[int, int, mido.Message]] = [
            (0, -5, mido.Message("control_change", channel=channel, control=101, value=0)),
            (0, -4, mido.Message("control_change", channel=channel, control=100, value=0)),
            (0, -3, mido.Message("control_change", channel=channel, control=6, value=bend_semitones)),
            (0, -2, mido.Message("control_change", channel=channel, control=38, value=bend_cents)),
            (0, -1, mido.Message("control_change", channel=channel, control=101, value=127)),
            (0, 0, mido.Message("control_change", channel=channel, control=100, value=127)),
            (0, 1, mido.Message("program_change", channel=channel, program=program)),
            (0, 2, mido.Message("pitchwheel", channel=channel, pitch=pitch_bend)),
        ]

        for midi_note, start, end, velocity in notes:
            start_tick = to_ticks(start)
            end_tick = max(start_tick + 1, to_ticks(end))
            safe_velocity = min(127, max(1, velocity))
            absolute_events.append((
                end_tick, 3,
                mido.Message("note_off", channel=channel, note=midi_note, velocity=0),
            ))
            absolute_events.append((
                start_tick, 4,
                mido.Message("note_on", channel=channel, note=midi_note, velocity=safe_velocity),
            ))

        absolute_events.sort(key=lambda event: (event[0], event[1]))
        previous_tick = 0
        for tick, _, message in absolute_events:
            message.time = tick - previous_tick
            track.append(message)
            previous_tick = tick

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(str(path))
    return path
