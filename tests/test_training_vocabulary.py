import pytest

from midi_transformer.training import _training_vocabulary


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
