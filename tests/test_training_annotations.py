import pytest
import json

import numpy as np

from midi_transformer.training import _collect_labels, _make_targets, validate_training_manifest


def test_timestamped_segments_label_maqam_jins_and_ornaments():
    annotation = {
        "maqam": "Bayati",
        "iqa": "Maqsum",
        "segments": [
            {"start": 0.0, "end": 1.0, "maqam": "Bayati", "jins": "Bayati"},
            {"start": 1.0, "end": 2.0, "maqam": "Rast", "jins": "Rast"},
        ],
        "ornaments": [{"start": 0.5, "end": 0.8, "type": "trill"}],
        "modulations": [
            {"start": 1.0, "end": 1.5, "from_maqam": "Bayati", "to_maqam": "Rast"}
        ],
        "rhythm_annotations_complete": True,
        "beat_times": [0.0, 0.5, 1.0],
        "downbeat_times": [0.0, 1.0],
        "percussion_annotations_complete": True,
        "percussion_events": [{"time": 0.5, "type": "dum", "duration": 0.1}],
        "pitch_contour": [
            {"time": 0.0, "midi_cents": 6000.0},
            {"time": 1.0, "midi_cents": 6100.0},
        ],
    }
    labels = _collect_labels(annotation)
    vocab = {
        task: {label: index for index, label in enumerate(sorted(values))}
        for task, values in labels.items()
    }
    targets, iqa, pitch_cents, beat, downbeat = _make_targets(annotation, 20, 10.0, vocab)

    assert targets["maqam"][1] == vocab["maqam"]["Bayati"]
    assert targets["maqam"][15] == vocab["maqam"]["Rast"]
    assert targets["jins"][15] == vocab["jins"]["Rast"]
    assert targets["ornament"][6] == vocab["ornament"]["trill"]
    assert targets["modulation"][12] == vocab["modulation"]["Bayati->Rast"]
    assert iqa == vocab["iqa"]["Maqsum"]
    assert pitch_cents[5] == 60.5
    assert np.isnan(pitch_cents[15])
    assert targets["percussion"][5] == vocab["percussion"]["dum"]
    assert targets["percussion"][10] != vocab["percussion"]["dum"]
    assert beat[5] == 1.0 and beat[10] == 1.0
    assert downbeat[0] == 1.0 and downbeat[10] == 1.0
    assert downbeat[5] == 0.0
    assert not np.isnan(beat[15])


def test_manifest_validator_checks_feature_paths_shapes_and_labels(tmp_path):
    np.save(tmp_path / "song.npy", np.ones((12, 183), dtype=np.float32))
    (tmp_path / "song.json").write_text(
        json.dumps({"maqam": "Bayati", "iqa": "Maqsum"}),
        encoding="utf-8",
    )
    (tmp_path / "manifest.csv").write_text(
        "recording_id,group_id,feature_path,annotation_path,source_url,source_doi,license,rights_status,rights_evidence,commercial_use,attribution\n"
        "song-a,session-a,song.npy,song.json,https://example.org/song,10.0000/example,CC BY 4.0,verified_open_license,https://example.org/license,allowed,Public-domain field recording\n",
        encoding="utf-8",
    )

    report = validate_training_manifest(tmp_path / "manifest.csv")
    assert report["recordings"] == 1
    assert report["feature_dim"] == 183
    assert report["labels"]["maqam"] == ["Bayati"]



def test_pitch_contour_rejects_duplicate_or_non_finite_timestamps():
    from midi_transformer.training import _make_targets

    annotation = {
        "pitch_contour": [
            {"time": 0.0, "midi_cents": 6000},
            {"time": 0.0, "midi_cents": 6050},
        ]
    }
    vocabulary = {
        "maqam": {}, "jins": {}, "ornament": {}, "modulation": {},
        "percussion": {}, "iqa": {},
    }
    with pytest.raises(ValueError, match="strictly increasing"):
        _make_targets(annotation, 10, 10.0, vocabulary)



def test_partial_percussion_annotation_does_not_create_false_silence_targets():
    annotation = {
        "percussion_events": [{"time": 0.5, "type": "dum", "duration": 0.1}],
        "percussion_annotations_complete": False,
    }
    labels = _collect_labels(annotation)
    assert labels["percussion"] == {"dum"}
    vocabulary = {
        "maqam": {}, "jins": {}, "ornament": {}, "modulation": {},
        "percussion": {"dum": 0}, "iqa": {},
    }

    targets, _, _, _, _ = _make_targets(annotation, 20, 10.0, vocabulary)

    assert targets["percussion"][5] == 0
    assert targets["percussion"][10] == -100


def test_complete_rhythm_annotation_requires_beat_and_downbeat_arrays():
    annotation = {"rhythm_annotations_complete": True}
    vocabulary = {
        "maqam": {}, "jins": {}, "ornament": {}, "modulation": {},
        "percussion": {}, "iqa": {},
    }

    with pytest.raises(ValueError, match="beat_times and downbeat_times"):
        _make_targets(annotation, 20, 10.0, vocabulary)
