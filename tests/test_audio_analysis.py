import numpy as np

from midi_transformer.audio_analysis import rank_iqa_templates
from midi_transformer.datasets import DATASETS


def test_iqa_templates_return_ranked_rhythm_hypotheses():
    times = np.arange(0.0, 40.0, 0.01)
    onset = np.zeros_like(times)
    onset[::50] = 1.0
    result = rank_iqa_templates(onset, times, tempo_bpm=120, top_n=20)

    assert result
    assert result[0].score >= result[-1].score
    assert any(item.name == "Maqsum" for item in result)
    assert all(0.0 <= item.score <= 1.0 for item in result)
    by_name = {item.name: item for item in result}
    assert by_name["Samai Thaqil"].meter == "10/8"


def test_dataset_catalog_separates_audio_from_derived_features():
    records = {item.name: item for item in DATASETS}
    assert records["Yemeni Music Genres Dataset (YMGD)"].category == "audio"
    assert records["Open Corpus for Arabic Maqam Recognition (OCMR)"].category == "derived-pitch-features"
    assert "Non-commercial" in records["Open Research Dataset of the 1932 Cairo Congress (ORD-CC32)"].commercial_use



def test_iqa_ranking_searches_full_cycle_phase_not_only_first_beat():
    from midi_transformer.audio_analysis import IQA_TEMPLATES

    times = np.arange(0.0, 40.0, 0.01)
    onset = np.zeros_like(times)
    tempo = 120
    beat_period = 60.0 / tempo
    template = IQA_TEMPLATES["maqsum"][1]
    phase_shift = beat_period  # The actual cycle starts one beat after the detected grid.

    for cycle_start in np.arange(0.0, 38.0, 2.0):
        for index, weight in enumerate(template):
            time = cycle_start + phase_shift + index * beat_period / 2.0
            frame = int(round(time / 0.01))
            if frame < len(onset):
                onset[frame] = weight

    result = rank_iqa_templates(
        onset,
        times,
        tempo_bpm=tempo,
        beat_times=np.arange(0.0, 40.0, beat_period),
        top_n=20,
    )
    by_name = {item.name: item for item in result}

    assert by_name["Maqsum"].score >= 0.9



def test_rhythm_ranker_rejects_non_increasing_frame_times():
    times = np.asarray([0.0, 0.1, 0.1, 0.3])
    onset = np.asarray([0.0, 1.0, 0.0, 1.0])

    import pytest
    with pytest.raises(ValueError, match="strictly increasing"):
        rank_iqa_templates(onset, times, tempo_bpm=120)


def test_rhythm_ranker_rejects_empty_result_limit():
    with pytest.raises(ValueError, match="top_n"):
        rank_iqa_templates(np.ones(8), np.arange(8) / 10, tempo_bpm=120, top_n=0)
