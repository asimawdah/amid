"""Default audio-domain analysis for rhythm, tempo and microtonal features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json


@dataclass(frozen=True)
class RhythmCandidate:
    name: str
    meter: str
    beats_per_cycle: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Transparent onset-accent templates: useful for ranked hypotheses, not
# authoritative notation for every regional performance of an iqa'.
IQA_TEMPLATES: dict[str, tuple[int, tuple[float, ...]]] = {
    "maqsum": (4, (1.0, 0.0, 0.55, 0.0, 0.85, 0.45, 0.0, 0.55)),
    "baladi": (4, (1.0, 0.45, 0.25, 0.9, 0.45, 0.25, 0.7, 0.25)),
    "saidi": (4, (1.0, 0.0, 0.5, 0.9, 0.0, 0.8, 0.45, 0.0)),
    "wahda": (4, (1.0, 0.0, 0.45, 0.0, 0.75, 0.0, 0.4, 0.0)),
    "masmudi_saghir": (4, (1.0, 0.0, 0.35, 0.65, 0.0, 0.35, 0.0, 0.65)),
    "malfuf": (2, (1.0, 0.45, 0.0, 0.75)),
    "ayyub": (2, (1.0, 0.0, 0.0, 0.6)),
    "samai_thaqil": (5, (1.0, 0.0, 0.35, 0.0, 0.45, 0.0, 0.75, 0.0, 0.35, 0.0)),
    "wahda_kabira": (8, (1.0, 0.0, 0.3, 0.0, 0.45, 0.0, 0.3, 0.0, 0.75, 0.0, 0.3, 0.0, 0.45, 0.0, 0.3, 0.0)),
}


def _float_scalar(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        import numpy as np
        array = np.asarray(value).reshape(-1)
        return float(array[0]) if array.size else 0.0


def rank_iqa_templates(
    onset_envelope, frame_times, tempo_bpm: float, *, beat_times=None, top_n: int = 5
):
    """Rank cyclic onset patterns by normalized correlation with the beat grid."""
    import numpy as np

    signal = np.asarray(onset_envelope, dtype=np.float64)
    times = np.asarray(frame_times, dtype=np.float64)
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if not np.isfinite(tempo_bpm) or tempo_bpm <= 0:
        return []
    if signal.ndim != 1 or times.ndim != 1 or signal.size < 4 or times.size != signal.size:
        return []
    if not np.isfinite(signal).all() or not np.isfinite(times).all():
        raise ValueError("Onset and frame-time arrays must contain only finite values.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("frame_times must be strictly increasing.")
    if signal.max(initial=0.0) <= 0:
        return []
    scale = max(float(np.percentile(signal, 95)), 1e-8)
    signal = np.clip(signal / scale, 0.0, 1.5)
    beat_period = 60.0 / tempo_bpm
    beat_grid = np.asarray(beat_times, dtype=np.float64) if beat_times is not None else np.asarray([])
    cycle_origin = float(beat_grid[0]) if beat_grid.size else float(times[0])
    duration = float(times[-1] - cycle_origin)
    ranked = []

    for name, (beats, weights) in IQA_TEMPLATES.items():
        template = np.asarray(weights, dtype=np.float64)
        cycle_seconds = beats * beat_period
        cycles = int(duration // cycle_seconds)
        if cycles < 1:
            continue
        best = 0.0
        # Beat tracking usually identifies pulses, not the true downbeat. Search
        # every half-beat phase within the full cycle, then compare only complete
        # cycles so no edge samples are repeated by np.interp's endpoint clamp.
        step_seconds = beat_period / 2.0
        last_template_offset = (len(template) - 1) * step_seconds
        for phase_step in range(len(template)):
            phase = phase_step * step_seconds
            latest_cycle_origin = float(times[-1]) - phase - last_template_offset
            if latest_cycle_origin < cycle_origin:
                continue
            phase_cycles = int((latest_cycle_origin - cycle_origin) // cycle_seconds) + 1
            observed = []
            expected = []
            for cycle in range(phase_cycles):
                origin = cycle_origin + phase + cycle * cycle_seconds
                for index, weight in enumerate(template):
                    instant = origin + index * step_seconds
                    observed.append(float(np.interp(instant, times, signal)))
                    expected.append(float(weight))
            x = np.asarray(observed)
            y = np.asarray(expected)
            if x.size < 4 or x.std() < 1e-8 or y.std() < 1e-8:
                continue
            correlation = float(np.corrcoef(x, y)[0, 1])
            if np.isfinite(correlation):
                best = max(best, (correlation + 1.0) / 2.0)

        ranked.append(
            RhythmCandidate(
                name=name.replace("_", " ").title(),
                meter=(
                    "10/8" if name == "samai_thaqil"
                    else ("8/4" if name == "wahda_kabira" else f"{beats}/4")
                ),
                beats_per_cycle=beats,
                score=round(best, 4),
            )
        )
    return sorted(ranked, key=lambda item: item.score, reverse=True)[:top_n]


def extract_sequence_features(
    audio_path: str | Path,
    *,
    sample_rate: int = 22050,
    hop_length: int = 512,
    bins_per_octave: int = 36,
    octaves: int = 5,
):
    """Extract 20-cent CQT and rhythm/timbre features as [frames, 183] float32."""
    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Feature extraction requires librosa. Install midi-transformer[analysis]."
        ) from exc

    if sample_rate <= 0 or hop_length <= 0 or bins_per_octave < 12 or octaves < 1:
        raise ValueError(
            "sample_rate/hop_length/octaves must be positive and bins_per_octave >= 12."
        )
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    source = Path(audio_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {source}")
    audio, sr = librosa.load(str(source), sr=sample_rate, mono=True)
    if not audio.size:
        raise ValueError("Audio file is empty.")

    harmonic, percussive = librosa.effects.hpss(audio)
    cqt = np.abs(
        librosa.cqt(
            harmonic,
            sr=sr,
            hop_length=hop_length,
            fmin=librosa.note_to_hz("C2"),
            n_bins=bins_per_octave * octaves,
            bins_per_octave=bins_per_octave,
        )
    )
    cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
    tonal = np.clip((cqt_db + 80.0) / 80.0, 0.0, 1.0).T
    frame_count = tonal.shape[0]

    onset = librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=hop_length)
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=hop_length)[0]

    def align(values):
        values = np.asarray(values, dtype=np.float32)
        if values.size == frame_count:
            return values
        return np.interp(
            np.linspace(0.0, 1.0, frame_count),
            np.linspace(0.0, 1.0, max(1, values.size)),
            values if values.size else np.zeros(1, dtype=np.float32),
        ).astype(np.float32)

    rhythm = align(onset)
    energy = align(rms)
    brightness = align(centroid)
    rhythm /= max(float(rhythm.max(initial=0.0)), 1e-8)
    energy /= max(float(energy.max(initial=0.0)), 1e-8)
    brightness /= max(float(brightness.max(initial=0.0)), 1e-8)
    features = np.column_stack([tonal, rhythm, energy, brightness]).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Feature extraction generated non-finite values.")
    return features


def analyze_audio_file(audio_path: str | Path, *, sample_rate: int = 22050) -> dict[str, Any]:
    """Estimate tempo/beat grid and ranked iqa' candidates from the audio."""
    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Automatic rhythm analysis requires librosa. Install midi-transformer[analysis]."
        ) from exc

    source = Path(audio_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {source}")
    audio, sr = librosa.load(str(source), sr=sample_rate, mono=True)
    if not audio.size:
        raise ValueError("Audio file is empty.")

    _, percussive = librosa.effects.hpss(audio)
    hop_length = 512
    onset = librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=hop_length)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset, sr=sr, hop_length=hop_length, trim=False
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
    frame_times = librosa.frames_to_time(
        np.arange(len(onset)), sr=sr, hop_length=hop_length
    )
    bpm = _float_scalar(tempo)
    candidates = rank_iqa_templates(onset, frame_times, bpm, beat_times=beat_times)
    meters: dict[str, float] = {}
    for candidate in candidates:
        meters[candidate.meter] = max(meters.get(candidate.meter, 0.0), candidate.score)

    return {
        "schema_version": 1,
        "audio_file": source.name,
        "duration_seconds": round(float(len(audio) / sr), 3),
        "sample_rate": sr,
        "tempo_bpm": round(bpm, 2) if bpm > 0 else None,
        "beat_times_seconds": [round(float(value), 4) for value in beat_times],
        "meter_candidates": [
            {"meter": meter, "score": round(score, 4)}
            for meter, score in sorted(meters.items(), key=lambda pair: pair[1], reverse=True)
        ],
        "iqa_candidates": [item.to_dict() for item in candidates],
        "method": (
            "Librosa beat tracking and cyclic onset-template correlation. "
            "Scores are ranking similarities, not calibrated probabilities."
        ),
    }


def write_analysis_report(report: dict[str, Any], output_path: str | Path) -> Path:
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
