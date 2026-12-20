import pytest

torch = pytest.importorskip("torch")

from midi_transformer.model_inference import _decode_event_times


def test_event_decoder_returns_local_beat_peaks_with_times():
    logits = torch.tensor([[-4.0, 3.0, -4.0, -4.0, 2.0, -4.0, -4.0, 3.5]])
    events = _decode_event_times(
        logits, sample_rate=100, hop_length=10, threshold=0.5, minimum_separation_ms=350
    )

    assert [event["time"] for event in events] == [0.1, 0.7]
    assert events[0]["confidence"] > 0.9
