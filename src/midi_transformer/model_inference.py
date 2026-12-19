"""Inference with a user-trained AMID Arabic sequence checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _decode_segments(logits, vocabulary: dict[str, int], *, sample_rate: int, hop_length: int):
    import numpy as np

    if not vocabulary:
        return []
    probabilities = logits.softmax(dim=-1)[0].detach().cpu().numpy()
    ids = probabilities.argmax(axis=-1)
    labels_by_id = {int(index): name for name, index in vocabulary.items()}
    result = []
    start = 0
    while start < len(ids):
        label_id = int(ids[start])
        end = start + 1
        while end < len(ids) and int(ids[end]) == label_id:
            end += 1
        label = labels_by_id.get(label_id)
        if label is not None:
            confidence = float(probabilities[start:end, label_id].mean())
            result.append({
                "start": round(start * hop_length / sample_rate, 3),
                "end": round(end * hop_length / sample_rate, 3),
                "label": label,
                "confidence": round(confidence, 4),
            })
        start = end
    return result


def _decode_event_times(
    logits,
    *,
    sample_rate: int,
    hop_length: int,
    threshold: float = 0.5,
    minimum_separation_ms: float = 100.0,
) -> list[dict[str, float]]:
    """Decode local maxima from a trained beat/downbeat probability track."""
    import numpy as np
    import torch

    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between zero and one.")
    if minimum_separation_ms < 0:
        raise ValueError("minimum_separation_ms cannot be negative.")
    probabilities = torch.sigmoid(logits)[0].detach().cpu().numpy()
    if not len(probabilities):
        return []
    left = np.r_[-np.inf, probabilities[:-1]]
    right = np.r_[probabilities[1:], -np.inf]
    peak_indices = np.flatnonzero(
        (probabilities >= threshold)
        & (probabilities >= left)
        & (probabilities > right)
    )
    # Non-maximum suppression keeps only the strongest event within the
    # requested time tolerance.
    minimum_frames = max(
        1, int(round(minimum_separation_ms * sample_rate / (1000.0 * hop_length)))
    )
    selected: list[int] = []
    for index in sorted(peak_indices, key=lambda item: probabilities[item], reverse=True):
        if all(abs(int(index) - kept) >= minimum_frames for kept in selected):
            selected.append(int(index))
    selected.sort()
    return [
        {
            "time": round(index * hop_length / sample_rate, 4),
            "confidence": round(float(probabilities[index]), 4),
        }
        for index in selected
    ]


def _decode_event_times(
    logits,
    *,
    sample_rate: int,
    hop_length: int,
    threshold: float = 0.5,
    minimum_separation_ms: float = 100.0,
) -> list[dict[str, float]]:
    """Decode beat/downbeat peaks from a trained frame-wise probability head."""
    import numpy as np
    import torch

    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between zero and one.")
    if minimum_separation_ms < 0:
        raise ValueError("minimum_separation_ms cannot be negative.")
    probabilities = torch.sigmoid(logits)[0].detach().cpu().numpy()
    if not len(probabilities):
        return []
    left = np.r_[-np.inf, probabilities[:-1]]
    right = np.r_[probabilities[1:], -np.inf]
    peaks = np.flatnonzero(
        (probabilities >= threshold)
        & (probabilities >= left)
        & (probabilities > right)
    )
    minimum_frames = max(
        1, int(round(minimum_separation_ms * sample_rate / (1000.0 * hop_length)))
    )
    selected: list[int] = []
    for index in sorted(peaks, key=lambda item: probabilities[item], reverse=True):
        if all(abs(int(index) - kept) >= minimum_frames for kept in selected):
            selected.append(int(index))
    return [
        {
            "time": round(index * hop_length / sample_rate, 4),
            "confidence": round(float(probabilities[index]), 4),
        }
        for index in sorted(selected)
    ]


def analyze_with_trained_model(
    audio_path: str | Path,
    checkpoint_path: str | Path,
    *,
    chunk_frames: int = 4096,
    context_frames: int = 32,
) -> dict[str, Any]:
    """Run a trained checkpoint and decode maqam/jins/ornament/iqa' estimates.

    Only load checkpoints you trust. On current PyTorch versions, loading uses
    weights_only=True so the checkpoint is restricted to tensor/basic objects.
    """
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive.")
    if context_frames < 0:
        raise ValueError("context_frames cannot be negative.")

    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Model inference requires PyTorch and NumPy. Install midi-transformer[arabic-ml]."
        ) from exc

    model_file = Path(checkpoint_path).expanduser()
    if not model_file.is_file():
        raise FileNotFoundError(f"Arabic model checkpoint not found: {model_file}")
    try:
        checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_file, map_location="cpu")
    if checkpoint.get("architecture") != "amid-arabic-sequence-v5":
        raise ValueError("Unsupported AMID Arabic model checkpoint architecture.")

    from midi_transformer.arabic_model import ArabicSequenceModel
    from midi_transformer.audio_analysis import extract_sequence_features

    config = checkpoint.get("feature_config", {})
    sample_rate = int(config.get("sample_rate", 22050))
    hop_length = int(config.get("hop_length", 512))
    if sample_rate <= 0 or hop_length <= 0:
        raise ValueError("Checkpoint sample_rate and hop_length must be positive.")
    features = extract_sequence_features(
        audio_path,
        sample_rate=sample_rate,
        hop_length=hop_length,
        bins_per_octave=int(config.get("bins_per_octave", 36)),
        octaves=int(config.get("octaves", 5)),
    )
    if features.shape[1] != int(checkpoint["feature_dim"]):
        raise ValueError(
            "Audio feature dimension differs from this checkpoint. "
            "Use the same feature configuration that was used for training."
        )

    labels = checkpoint["labels"]
    model = ArabicSequenceModel(
        int(checkpoint["feature_dim"]),
        maqam_classes=len(labels.get("maqam", {})),
        jins_classes=len(labels.get("jins", {})),
        ornament_classes=len(labels.get("ornament", {})),
        modulation_classes=len(labels.get("modulation", {})),
        percussion_classes=len(labels.get("percussion", {})),
        iqa_classes=len(labels.get("iqa", {})),
        hidden_channels=int(checkpoint.get("hidden_channels", 128)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    sequence_chunks = {
        task: [] for task in ("maqam", "jins", "ornament", "modulation", "percussion")
    }
    pitch_chunks = []
    beat_chunks = []
    downbeat_chunks = []
    rhythm_logits = []
    rhythm_weights = []
    total_frames = len(features)
    if total_frames == 0:
        raise ValueError("Feature extractor returned no frames.")

    with torch.inference_mode():
        for central_start in range(0, total_frames, chunk_frames):
            central_end = min(total_frames, central_start + chunk_frames)
            input_start = max(0, central_start - context_frames)
            input_end = min(total_frames, central_end + context_frames)
            chunk = torch.from_numpy(features[input_start:input_end]).unsqueeze(0).to(device)
            lengths = torch.tensor([input_end - input_start], device=device)
            output = model(chunk, lengths=lengths)
            local_start = central_start - input_start
            local_end = local_start + central_end - central_start
            for task in sequence_chunks:
                sequence_chunks[task].append(output[task][:, local_start:local_end].cpu())
            pitch_chunks.append(output["pitch_midi"][:, local_start:local_end].cpu())
            beat_chunks.append(output["beat"][:, local_start:local_end].cpu())
            downbeat_chunks.append(output["downbeat"][:, local_start:local_end].cpu())
            rhythm_logits.append(output["iqa"].cpu())
            rhythm_weights.append(central_end - central_start)

    sequence_logits = {
        task: torch.cat(chunks, dim=1)
        for task, chunks in sequence_chunks.items()
    }
    pitch_values = torch.cat(pitch_chunks, dim=1)[0].numpy() * 100.0
    beat_logits = torch.cat(beat_chunks, dim=1)
    downbeat_logits = torch.cat(downbeat_chunks, dim=1)
    beat_logits = torch.cat(beat_chunks, dim=1)
    downbeat_logits = torch.cat(downbeat_chunks, dim=1)
    if checkpoint.get("pitch_cents_supervised", False):
        frame_rate = sample_rate / hop_length
        stride = max(1, round(frame_rate / 10.0))
        pitch_contour = [
            {
                "time": round(index * hop_length / sample_rate, 3),
                "midi_cents": round(float(pitch_values[index]), 2),
            }
            for index in range(0, len(pitch_values), stride)
        ]
    else:
        pitch_contour = None
    output: dict[str, Any] = {
        "checkpoint": str(model_file),
        "device": str(device),
        "feature_frames": total_frames,
        "lead_pitch_contour": pitch_contour,
        "maqam_segments": _decode_segments(
            sequence_logits["maqam"], labels.get("maqam", {}),
            sample_rate=sample_rate, hop_length=hop_length,
        ),
        "jins_segments": _decode_segments(
            sequence_logits["jins"], labels.get("jins", {}),
            sample_rate=sample_rate, hop_length=hop_length,
        ),
        "ornament_segments": _decode_segments(
            sequence_logits["ornament"], labels.get("ornament", {}),
            sample_rate=sample_rate, hop_length=hop_length,
        ),
        "modulation_segments": _decode_segments(
            sequence_logits["modulation"], labels.get("modulation", {}),
            sample_rate=sample_rate, hop_length=hop_length,
        ),
        "percussion_segments": [
            segment for segment in _decode_segments(
                sequence_logits["percussion"], labels.get("percussion", {}),
                sample_rate=sample_rate, hop_length=hop_length,
            ) if segment["label"] != "__no_percussion__"
        ] if checkpoint.get("percussion_supervised", False) else None,
        "beat_events": _decode_event_times(
            beat_logits, sample_rate=sample_rate, hop_length=hop_length,
        ) if checkpoint.get("beat_supervised", False) else None,
        "downbeat_events": _decode_event_times(
            downbeat_logits, sample_rate=sample_rate, hop_length=hop_length,
            minimum_separation_ms=200.0,
        ) if checkpoint.get("downbeat_supervised", False) else None,
        "percussion_segments": [
            segment for segment in _decode_segments(
                sequence_logits["percussion"], labels.get("percussion", {}),
                sample_rate=sample_rate, hop_length=hop_length,
            ) if segment["label"] != "__no_percussion__"
        ] if checkpoint.get("percussion_supervised", False) else None,
        "beat_events": _decode_event_times(
            beat_logits, sample_rate=sample_rate, hop_length=hop_length
        ) if checkpoint.get("beat_supervised", False) else None,
        "downbeat_events": _decode_event_times(
            downbeat_logits, sample_rate=sample_rate, hop_length=hop_length,
            minimum_separation_ms=200.0,
        ) if checkpoint.get("downbeat_supervised", False) else None,
    }
    if labels.get("iqa"):
        combined_logits = sum(
            chunk * weight for chunk, weight in zip(rhythm_logits, rhythm_weights)
        ) / max(1, sum(rhythm_weights))
        probabilities = combined_logits.softmax(dim=-1)[0]
        index = int(probabilities.argmax().item())
        label = next(
            (name for name, value in labels["iqa"].items() if int(value) == index),
            None,
        )
        output["iqa_prediction"] = {
            "label": label,
            "confidence": round(float(probabilities[index].item()), 4),
        }
    else:
        output["iqa_prediction"] = None
    output["method"] = (
        "User-trained AMID temporal model. Confidence values are model scores; "
        "calibration and held-out evaluation are required before production use."
    )
    return output
