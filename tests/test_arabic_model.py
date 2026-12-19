import pytest

torch = pytest.importorskip("torch")

from midi_transformer.arabic_model import ArabicSequenceModel


def _make_model():
    return ArabicSequenceModel(
        feature_dim=183,
        maqam_classes=3,
        jins_classes=4,
        ornament_classes=5,
        modulation_classes=2,
        percussion_classes=6,
        iqa_classes=3,
        hidden_channels=16,
    )


def test_model_has_all_arabic_music_heads_and_expected_shapes():
    model = _make_model().eval()
    features = torch.randn(2, 64, 183)

    with torch.inference_mode():
        output = model(features, lengths=torch.tensor([64, 48]))

    assert output["maqam"].shape == (2, 64, 3)
    assert output["jins"].shape == (2, 64, 4)
    assert output["ornament"].shape == (2, 64, 5)
    assert output["modulation"].shape == (2, 64, 2)
    assert output["percussion"].shape == (2, 64, 6)
    assert output["beat"].shape == (2, 64)
    assert output["downbeat"].shape == (2, 64)
    assert output["pitch_midi"].shape == (2, 64)
    assert output["iqa"].shape == (2, 3)


def test_iqa_pooling_is_invariant_to_zero_padding():
    model = _make_model().eval()
    song = torch.randn(1, 41, 183)
    padded = torch.cat([song, torch.zeros(1, 17, 183)], dim=1)

    with torch.inference_mode():
        original = model(song, lengths=torch.tensor([41]))
        with_padding = model(padded, lengths=torch.tensor([41]))

    torch.testing.assert_close(original["iqa"], with_padding["iqa"], rtol=1e-5, atol=1e-6)
    for task in ("maqam", "jins", "ornament", "modulation", "percussion"):
        torch.testing.assert_close(
            original[task], with_padding[task][:, :41], rtol=1e-5, atol=1e-6
        )
    for task in ("beat", "downbeat"):
        torch.testing.assert_close(
            original[task], with_padding[task][:, :41], rtol=1e-5, atol=1e-6
        )
    torch.testing.assert_close(
        original["pitch_midi"], with_padding["pitch_midi"][:, :41],
        rtol=1e-5, atol=1e-6,
    )
