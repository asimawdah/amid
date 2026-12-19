import pytest

from midi_transformer.maqam import get_scale, normalize_tonic, snap_pitch_to_scale


def test_nahawand_is_natural_minor_pitch_collection():
    scale = get_scale("nahawand")
    assert scale.intervals_semitones == (0.0, 2.0, 3.0, 5.0, 7.0, 8.0, 10.0)


def test_tonic_accepts_flat_and_sharp_spellings():
    assert normalize_tonic("Bb") == "BB"
    assert normalize_tonic("F#") == "F#"


def test_rast_can_represent_a_quarter_tone():
    tuned = snap_pitch_to_scale(64, scale_name="rast", tonic="C")
    assert tuned.target_pitch == 63.5
    assert tuned.midi_note == 64
    assert tuned.pitch_bend == -2048


def test_nahawand_keeps_in_scale_note_unchanged():
    tuned = snap_pitch_to_scale(69, scale_name="nahawand", tonic="A")
    assert tuned.midi_note == 69
    assert tuned.pitch_bend == 0


def test_unknown_scale_has_actionable_error():
    with pytest.raises(ValueError, match="Supported scales"):
        get_scale("not-a-maqam")


@pytest.mark.parametrize("pitch", [-1, 128])
def test_midi_pitch_out_of_range_is_rejected(pitch):
    with pytest.raises(ValueError, match="between 0 and 127"):
        snap_pitch_to_scale(pitch, scale_name="nahawand", tonic="A")



def test_quarter_tone_tonic_spellings_are_normalized():
    assert normalize_tonic("E-half-flat") == "E_HALF_FLAT"
    assert normalize_tonic("A-half-flat") == "A_HALF_FLAT"
    assert normalize_tonic("B-half-flat") == "B_HALF_FLAT"
