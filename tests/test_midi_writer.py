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
        assert "no notes to write" in str(exc)
    else:
        raise AssertionError("Expected empty transcription to be rejected.")



def test_scale_export_keeps_percussion_on_general_midi_channel_10(tmp_path):
    pitched_note = SimpleNamespace(pitch=64, start=0.1, end=0.3, velocity=90)
    drum_note = SimpleNamespace(pitch=36, start=0.2, end=0.28, velocity=100)
    pitched = SimpleNamespace(program=0, is_drum=False, name="Lead", notes=[pitched_note])
    drums = SimpleNamespace(program=0, is_drum=True, name="Drums", notes=[drum_note])
    midi_data = SimpleNamespace(instruments=[pitched, drums])

    output = write_midi_with_scale(
        midi_data,
        tmp_path / "with-drums.mid",
        scale_name="rast",
        tonic="C",
    )
    converted = mido.MidiFile(output)
    drum_messages = [
        message
        for track in converted.tracks
        for message in track
        if not message.is_meta and message.channel == 9
    ]

    assert any(message.type == "note_on" and message.note == 36 for message in drum_messages)
