import pytest

from midi_transformer.training import _split_group_indices


def test_group_split_produces_three_disjoint_recording_sets():
    groups = [f"session-{index // 2}" for index in range(20)]
    train, validation, test = _split_group_indices(
        groups, validation_fraction=0.2, test_fraction=0.2, seed=123
    )

    train_groups = {groups[index] for index in train}
    validation_groups = {groups[index] for index in validation}
    test_groups = {groups[index] for index in test}

    assert train and validation and test
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)
    assert len(train) + len(validation) + len(test) == len(groups)


def test_group_split_is_deterministic():
    groups = [f"performer-{index}" for index in range(12)]
    first = _split_group_indices(groups, seed=19)
    second = _split_group_indices(groups, seed=19)
    assert first == second


def test_group_split_rejects_too_few_independent_groups():
    with pytest.raises(ValueError, match="At least three"):
        _split_group_indices(["same", "same", "second"])


def test_group_split_rejects_overlapping_holdout_fractions():
    with pytest.raises(ValueError, match="below 0.8"):
        _split_group_indices(
            [f"session-{index}" for index in range(10)],
            validation_fraction=0.45,
            test_fraction=0.4,
        )
