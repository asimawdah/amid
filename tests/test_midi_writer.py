from types import SimpleNamespace

import mido

from midi_transformer.midi_writer import write_midi_with_scale


def test_scale_export_writes_pitch_bend_and_note_events(tmp_path):
    note = SimpleNamespace(pitch=64, start=0.25, end=0.75, velocity=96)
    instrument = SimpleNamespace(program=0, is_drum=False, notes=[note])
    midi_data = SimpleNamespace(instruments=[instrument])

    output = write_midi_with_scale(
        midi_data,
        tmp_path / "rast-c.mid",
        scale_name="rast",
        tonic="C",
    )

    assert output.is_file()
    converted = mido.MidiFile(output)
    messages = [
        message
        for track in converted.tracks
        for message in track
        if not message.is_meta
    ]

    assert any(message.type == "pitchwheel" and message.pitch == -2048 for message in messages)
    assert any(message.type == "note_on" and message.note == 64 for message in messages)
    assert any(message.type == "note_off" and message.note == 64 for message in messages)


def test_scale_export_rejects_empty_transcription(tmp_path):
    midi_data = SimpleNamespace(instruments=[])

    try:
        write_midi_with_scale(
            midi_data,
            tmp_path / "empty.mid",
            scale_name="nahawand",
            tonic="A",
        )
    except ValueError as exc:
        assert "no pitched notes" in str(exc)
    else:
        raise AssertionError("Expected empty transcription to be rejected.")
