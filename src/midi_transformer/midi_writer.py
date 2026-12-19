"""MIDI writer with quarter-tone pitch-wheel tuning and percussion tracks."""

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
    """Write scale-constrained pitched notes and leave percussion unpitched.

    Notes with the same program, track name, and pitch-wheel offset share a MIDI
    channel. Percussion tracks remain on the General MIDI percussion channel.
    """
    if not 0 < bend_range_semitones <= 24:
        raise ValueError("Pitch-bend range must be greater than 0 and at most 24.")

    groups: dict[tuple[int, int, str], list[tuple[int, float, float, int]]] = defaultdict(list)
    drum_notes: list[tuple[int, float, float, int]] = []

    for instrument in midi_data.instruments:
        if getattr(instrument, "is_drum", False):
            for note in instrument.notes:
                if note.end > note.start:
                    drum_notes.append(
                        (int(note.pitch), float(note.start), float(note.end), int(note.velocity))
                    )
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
            label = str(getattr(instrument, "name", "") or f"Program {instrument.program}")
            groups[(int(instrument.program), tuned.pitch_bend, label)].append(
                (tuned.midi_note, float(note.start), float(note.end), int(note.velocity))
            )

    if not groups and not drum_notes:
        raise ValueError("The transcription contains no notes to write.")
    if len(groups) > len(MELODIC_CHANNELS):
        raise ValueError(
            f"The transcription needs {len(groups)} independently tuned MIDI channels, "
            f"but Standard MIDI 1.0 provides only {len(MELODIC_CHANNELS)} melodic channels."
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

    def add_note_events(events, channel, notes):
        for midi_note, start, end, velocity in notes:
            start_tick = to_ticks(start)
            end_tick = max(start_tick + 1, to_ticks(end))
            safe_velocity = min(127, max(1, velocity))
            events.append((
                end_tick, 3,
                mido.Message("note_off", channel=channel, note=midi_note, velocity=0),
            ))
            events.append((
                start_tick, 4,
                mido.Message("note_on", channel=channel, note=midi_note, velocity=safe_velocity),
            ))

    for channel, ((program, pitch_bend, label), notes) in zip(
        MELODIC_CHANNELS, sorted(groups.items())
    ):
        track = mido.MidiTrack()
        output.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=label[:120], time=0))

        events: list[tuple[int, int, mido.Message]] = [
            (0, -5, mido.Message("control_change", channel=channel, control=101, value=0)),
            (0, -4, mido.Message("control_change", channel=channel, control=100, value=0)),
            (0, -3, mido.Message("control_change", channel=channel, control=6, value=bend_semitones)),
            (0, -2, mido.Message("control_change", channel=channel, control=38, value=bend_cents)),
            (0, -1, mido.Message("control_change", channel=channel, control=101, value=127)),
            (0, 0, mido.Message("control_change", channel=channel, control=100, value=127)),
            (0, 1, mido.Message("program_change", channel=channel, program=max(0, min(127, program)))),
            (0, 2, mido.Message("pitchwheel", channel=channel, pitch=pitch_bend)),
        ]
        add_note_events(events, channel, notes)
        events.sort(key=lambda event: (event[0], event[1]))

        previous_tick = 0
        for tick, _, message in events:
            message.time = tick - previous_tick
            track.append(message)
            previous_tick = tick

    if drum_notes:
        drum_track = mido.MidiTrack()
        output.tracks.append(drum_track)
        drum_track.append(mido.MetaMessage("track_name", name="Drums", time=0))
        drum_events: list[tuple[int, int, mido.Message]] = []
        add_note_events(drum_events, 9, drum_notes)
        drum_events.sort(key=lambda event: (event[0], event[1]))
        previous_tick = 0
        for tick, _, message in drum_events:
            message.time = tick - previous_tick
            drum_track.append(message)
            previous_tick = tick

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(str(path))
    return path
