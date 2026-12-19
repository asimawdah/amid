import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from midi_transformer.separation import separate_audio


def test_separation_invokes_demucs_and_returns_stems(tmp_path, monkeypatch):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"audio")
    output_dir = tmp_path / "stems"

    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))

    def fake_run(command, **kwargs):
        assert command[1:6] == ["-m", "demucs.separate", "-n", "htdemucs", "-o"]
        destination = Path(command[6])
        stem_dir = destination / "htdemucs" / source.stem
        stem_dir.mkdir(parents=True)
        for name in ("vocals", "drums", "bass", "other"):
            (stem_dir / f"{name}.wav").write_bytes(b"stem")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("midi_transformer.separation.subprocess.run", fake_run)

    stems = separate_audio(source, output_dir, device="cpu", jobs=2)

    assert set(stems) == {"vocals", "drums", "bass", "other"}
    assert all(path.is_file() for path in stems.values())


def test_separation_rejects_invalid_model(tmp_path):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"audio")

    with pytest.raises(ValueError, match="Invalid Demucs model"):
        separate_audio(source, tmp_path / "out", model="../bad-model")


def test_separation_rejects_zero_jobs(tmp_path):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"audio")

    with pytest.raises(ValueError, match="jobs"):
        separate_audio(source, tmp_path / "out", jobs=0)
