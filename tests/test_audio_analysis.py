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
