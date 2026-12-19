import pytest

from midi_transformer.drums import _classify_spectral_frame, transcribe_drum_track


def test_drum_frequency_classifier_maps_low_frequency_to_kick_or_dum():
    assert _classify_spectral_frame(10, 1, 1, 1, "western") == "kick"
    assert _classify_spectral_frame(10, 1, 1, 1, "arabic") == "dum"


def test_drum_frequency_classifier_maps_bright_transient_to_riq():
    assert _classify_spectral_frame(0, 1, 1, 10, "arabic") == "riq"


def test_drumscript_is_not_used_for_arabic_kit_labels():
    with pytest.raises(ValueError, match="Arabic percussion"):
        transcribe_drum_track("not-used.wav", style="arabic", engine="drumscript")
