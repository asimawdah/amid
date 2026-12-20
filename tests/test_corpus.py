import pytest

from midi_transformer.corpus import validate_corpus_manifest


def _write_manifest(tmp_path, *, commercial="allowed", rights_status="verified_open_license"):
    (tmp_path / "features.npy").write_bytes(b"placeholder")
    (tmp_path / "annotations.json").write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.csv").write_text(
        "recording_id,group_id,feature_path,annotation_path,source_url,source_doi,"
        "license,rights_status,rights_evidence,commercial_use,attribution\n"
        f"track-01,artist-session-01,features.npy,annotations.json,"
        f"https://example.org/source,,CC BY 4.0,{rights_status},"
        f"https://example.org/license,{commercial},Example artist / archive\n",
        encoding="utf-8",
    )
    return tmp_path / "manifest.csv"


def test_manifest_requires_explicit_source_and_rights_evidence(tmp_path):
    manifest = _write_manifest(tmp_path)

    report = validate_corpus_manifest(manifest)

    assert report["recordings"] == 1
    assert report["independent_groups"] == 1
    assert report["all_recordings_commercially_cleared"] is True
    assert "Validation checks declared metadata" in report["notice"]


def test_commercial_training_rejects_research_only_sources(tmp_path):
    manifest = _write_manifest(
        tmp_path, commercial="not_allowed", rights_status="research_only"
    )

    with pytest.raises(ValueError, match="commercial training was requested"):
        validate_corpus_manifest(manifest, commercial_use=True)

    report = validate_corpus_manifest(manifest, commercial_use=False)
    assert report["model_reuse_scope"].startswith("research/non-commercial")


def test_manifest_rejects_unknown_or_unverified_rights(tmp_path):
    manifest = _write_manifest(tmp_path, rights_status="UNVERIFIED")

    with pytest.raises(ValueError, match="unsupported rights_status"):
        validate_corpus_manifest(manifest)


def test_manifest_rejects_missing_source_identity(tmp_path):
    manifest = _write_manifest(tmp_path)
    content = manifest.read_text(encoding="utf-8").replace(
        "https://example.org/source,,CC BY 4.0",
        ",,CC BY 4.0",
    )
    manifest.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="source_url or source_doi"):
        validate_corpus_manifest(manifest)



def test_manifest_rejects_duplicate_recording_ids_and_assets(tmp_path):
    manifest = _write_manifest(tmp_path)
    original = manifest.read_text(encoding="utf-8")
    header, row = original.splitlines()
    manifest.write_text("\n".join([header, row, row]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate recording_id"):
        validate_corpus_manifest(manifest)
