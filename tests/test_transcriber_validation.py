import pytest

from midi_transformer.transcriber import transcribe_audio


def test_transcriber_requires_midi_extension(tmp_path):
    source = tmp_path / "song.wav"
    source.write_bytes(b"audio")

    with pytest.raises(ValueError, match=".mid"):
        transcribe_audio(source, tmp_path / "output.txt")


def test_transcriber_checks_selected_scale_before_loading_model(tmp_path):
    source = tmp_path / "song.wav"
    source.write_bytes(b"audio")

    with pytest.raises(ValueError, match="Unknown scale"):
        transcribe_audio(source, tmp_path / "output.mid", scale_name="not-a-scale")


def test_transcriber_does_not_overwrite_without_force(tmp_path):
    source = tmp_path / "song.wav"
    source.write_bytes(b"audio")
    output = tmp_path / "output.mid"
    output.write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="already exists"):
        transcribe_audio(source, output)
