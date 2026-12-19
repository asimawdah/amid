import pretty_midi
import pytest

from midi_transformer.maqam_analysis import analyze_midi_data, _midi_pitch_distribution


def test_analyzer_returns_ranked_scale_candidates():
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    for index, pitch in enumerate([60, 62, 63, 65, 67, 68, 70]):
        instrument.notes.append(
            pretty_midi.Note(
                velocity=90,
                pitch=pitch,
                start=index * 0.5,
                end=index * 0.5 + 0.4,
            )
        )
    midi.instruments.append(instrument)

    candidates = analyze_midi_data(midi, top_n=5)

    assert len(candidates) == 5
    assert candidates[0].score >= candidates[-1].score
    assert candidates[0].notes_analyzed == 7
    assert all(0.0 <= candidate.score <= 1.0 for candidate in candidates)


def test_analyzer_ignores_drum_only_files():
    midi = pretty_midi.PrettyMIDI()
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    drums.notes.append(pretty_midi.Note(velocity=90, pitch=36, start=0, end=0.2))
    midi.instruments.append(drums)

    with pytest.raises(ValueError, match="No pitched MIDI notes"):
        analyze_midi_data(midi)



def test_pitch_bend_curve_is_integrated_over_note_time():
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.append(
        pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=1.0)
    )
    # A +1 semitone bend begins halfway through the note.
    instrument.pitch_bends.extend([
        pretty_midi.PitchBend(pitch=0, time=0.0),
        pretty_midi.PitchBend(pitch=4096, time=0.5),
    ])
    midi.instruments.append(instrument)

    histogram, note_count = _midi_pitch_distribution(midi, bend_range_semitones=2.0)

    assert note_count == 1
    assert histogram[0] == pytest.approx(histogram[2])
    assert histogram[0] > 0
    assert sum(histogram) == pytest.approx(100 / 127.0)
