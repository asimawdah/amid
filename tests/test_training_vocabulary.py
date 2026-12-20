import pytest

import numpy as np

from midi_transformer.training import _classification_metrics, _training_vocabulary


def test_training_vocabulary_excludes_validation_only_labels():
    annotations = [
        {"maqam": "Bayati", "iqa": "Maqsum"},
        {"maqam": "Rast", "iqa": "Baladi"},
        {"maqam": "Sikah", "iqa": "Saidi"},
    ]

    vocabulary, unseen = _training_vocabulary(
        annotations,
        train_indices=[0, 1],
        validation_indices=[2],
    )

    assert set(vocabulary["maqam"]) == {"Bayati", "Rast"}
    assert "Sikah" not in vocabulary["maqam"]
    assert unseen["maqam"] == ["Sikah"]
    assert unseen["iqa"] == ["Saidi"]


def test_training_vocabulary_requires_two_training_maqamat():
    with pytest.raises(ValueError, match="two distinct maqam labels"):
        _training_vocabulary(
            [{"maqam": "Bayati"}, {"maqam": "Rast"}],
            train_indices=[0],
            validation_indices=[1],
        )



def test_classification_metrics_report_macro_f1_and_confusion_matrix():
    confusion = np.asarray([[8, 2], [1, 9]], dtype=np.int64)
    metrics = _classification_metrics(confusion, {"Bayati": 0, "Rast": 1})

    assert metrics["accuracy"] == 0.85
    assert metrics["macro_f1"] == pytest.approx(0.8496, abs=1e-4)
    assert metrics["per_class"]["Bayati"]["support"] == 10
    assert metrics["confusion_matrix"] == [[8, 2], [1, 9]]
