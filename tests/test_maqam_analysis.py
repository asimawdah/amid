import pretty_midi
import pytest

from midi_transformer.maqam_analysis import analyze_midi_data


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
