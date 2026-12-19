"""Reproducible multi-task training for AMID's Arabic music model."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np


TASKS = ("maqam", "jins", "ornament", "modulation", "percussion")
IGNORE_INDEX = -100
PERCUSSION_SILENCE = "__no_percussion__"


def _read_manifest(path: str | Path) -> tuple[Path, list[dict[str, str]]]:
    manifest = Path(path).expanduser()
    if not manifest.is_file():
        raise FileNotFoundError(f"Training manifest not found: {manifest}")
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Training manifest contains no recordings.")
    for number, row in enumerate(rows, start=2):
        for field in ("feature_path", "annotation_path"):
            if not row.get(field):
                raise ValueError(f"Manifest row {number} is missing {field}.")
        for field in ("feature_path", "annotation_path"):
            candidate = (manifest.parent / row[field]).resolve()
            if not candidate.is_file():
                raise FileNotFoundError(f"Manifest row {number}: missing {candidate}")
            row[f"_{field}"] = str(candidate)
    return manifest, rows


def _read_annotation(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Annotation must be a JSON object: {path}")
    return value


def _modulation_label(event: dict[str, Any]) -> str | None:
    source = event.get("from_maqam", event.get("source_maqam", event.get("from")))
    target = event.get("to_maqam", event.get("target_maqam", event.get("to")))
    if source and target:
        return f"{source}->{target}"
    source_jins = event.get("from_jins", event.get("source_jins"))
    target_jins = event.get("to_jins", event.get("target_jins"))
    if source_jins and target_jins:
        return f"jins:{source_jins}->{target_jins}"
    label = event.get("type") or event.get("label")
    return str(label) if label else None


def _collect_labels(annotation: dict[str, Any]) -> dict[str, set[str]]:
    """Collect labels from one annotation without inventing unobserved classes."""
    labels = {task: set() for task in (*TASKS, "iqa")}
    for task in ("maqam", "jins", "iqa"):
        if annotation.get(task):
            labels[task].add(str(annotation[task]))

    segments = annotation.get("segments", [])
    for segment in segments:
        for task in ("maqam", "jins"):
            if segment.get(task):
                labels[task].add(str(segment[task]))
        for ornament in segment.get("ornaments", []):
            labels["ornament"].add(str(ornament))

    for event in annotation.get("ornaments", []):
        if event.get("type"):
            labels["ornament"].add(str(event["type"]))

    modulation_events = list(annotation.get("modulations", []))
    for segment in segments:
        modulation_events.extend(segment.get("modulations", []))
    for event in modulation_events:
        label = _modulation_label(event)
        if label:
            labels["modulation"].add(label)

    percussion_events = annotation.get("percussion_events", [])
    for event in percussion_events:
        label = event.get("type") or event.get("stroke")
        if label:
            labels["percussion"].add(str(label).strip().lower())
    if annotation.get("percussion_annotations_complete") is True:
        labels["percussion"].add(PERCUSSION_SILENCE)

    return labels


def _training_vocabulary(
    annotations: list[dict[str, Any]],
    train_indices: list[int],
    validation_indices: list[int],
) -> tuple[dict[str, dict[str, int]], dict[str, list[str]]]:
    """Build output classes from training recordings only."""
    collected = {task: set() for task in (*TASKS, "iqa")}
    for index in train_indices:
        for task, values in _collect_labels(annotations[index]).items():
            collected[task].update(values)
    if len(collected["maqam"]) < 2:
        raise ValueError(
            "The training split needs at least two distinct maqam labels. "
            "Add more independent performances or adjust validation_fraction/seed."
        )
    vocabulary = {
        task: {label: number for number, label in enumerate(sorted(values))}
        for task, values in collected.items()
    }

    validation_labels = {task: set() for task in (*TASKS, "iqa")}
    for index in validation_indices:
        for task, values in _collect_labels(annotations[index]).items():
            validation_labels[task].update(values)
    unseen = {
        task: sorted(values - set(vocabulary[task]))
        for task, values in validation_labels.items()
        if values - set(vocabulary[task])
    }
    return vocabulary, unseen


def validate_training_manifest(
    path: str | Path,
    *,
    commercial_use: bool = False,
) -> dict[str, Any]:
    """Validate features, labels, group splits and declared source rights."""
    from midi_transformer.corpus import validate_corpus_manifest

    provenance = validate_corpus_manifest(path, commercial_use=commercial_use)
    _, rows = _read_manifest(path)
    feature_dim = None
    labels = {task: set() for task in (*TASKS, "iqa")}
    groups = set()
    for number, row in enumerate(rows, start=2):
        features = np.load(row["_feature_path"], mmap_mode="r")
        if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
            raise ValueError(f"Row {number}: features must be [frames, feature_dim].")
        if feature_dim is None:
            feature_dim = int(features.shape[1])
        elif feature_dim != int(features.shape[1]):
            raise ValueError("Feature dimensions differ across recordings.")
        annotation = _read_annotation(row["_annotation_path"])
        for task, values in _collect_labels(annotation).items():
            labels[task].update(values)
        groups.add(
            row.get("group_id") or row.get("recording_id") or Path(row["_feature_path"]).stem
        )
    return {
        "recordings": len(rows),
        "feature_dim": feature_dim,
        "independent_groups": len(groups),
        "labels": {task: sorted(values) for task, values in labels.items()},
        "provenance": provenance,
    }


def _make_targets(
    annotation: dict[str, Any],
    frames: int,
    frame_rate: float,
    vocab: dict[str, dict[str, int]],
):
    """Convert reviewed second-based annotations into frame-aligned targets."""
    if frames < 1 or not np.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("frames and frame_rate must be positive.")

    targets = {
        task: np.full(frames, IGNORE_INDEX, dtype=np.int64)
        for task in TASKS
    }
    segments = annotation.get("segments", [])
    # A recording-level label supervises the full clip only when no timestamped
    # segments exist. With segments, gaps remain genuinely unlabelled.
    if not segments:
        for task in ("maqam", "jins"):
            label = annotation.get(task)
            if label and str(label) in vocab[task]:
                targets[task][:] = vocab[task][str(label)]

    for segment in segments:
        start = max(0, int(float(segment.get("start", 0.0)) * frame_rate))
        end = min(frames, int(float(segment.get("end", 0.0)) * frame_rate))
        if end <= start:
            continue
        for task in ("maqam", "jins"):
            label = segment.get(task)
            if label and str(label) in vocab[task]:
                targets[task][start:end] = vocab[task][str(label)]
        for label in segment.get("ornaments", []):
            if str(label) in vocab["ornament"]:
                targets["ornament"][start:end] = vocab["ornament"][str(label)]

    for event in annotation.get("ornaments", []):
        label = str(event.get("type", ""))
        if label not in vocab["ornament"]:
            continue
        start = max(0, int(float(event.get("start", 0.0)) * frame_rate))
        end = min(frames, int(float(event.get("end", 0.0)) * frame_rate))
        if end > start:
            targets["ornament"][start:end] = vocab["ornament"][label]

    modulation_events = list(annotation.get("modulations", []))
    for segment in segments:
        modulation_events.extend(segment.get("modulations", []))
    for event in modulation_events:
        label = _modulation_label(event)
        if not label or label not in vocab["modulation"]:
            continue
        start_time = float(event.get("start", event.get("time", 0.0)))
        end_time = float(event.get("end", start_time + 1.0 / frame_rate))
        if not np.isfinite(start_time) or not np.isfinite(end_time) or start_time < 0 or end_time <= start_time:
            raise ValueError("Modulation event times must be finite, non-negative and end after start.")
        start = int(start_time * frame_rate)
        if start >= frames:
            raise ValueError("Modulation event starts outside the recording.")
        end = min(frames, max(start + 1, int(np.ceil(end_time * frame_rate))))
        targets["modulation"][start:end] = vocab["modulation"][label]

    # Partial percussion annotations supply positive examples only; every
    # unreviewed frame remains IGNORE_INDEX instead of being called silence.
    percussion_events = annotation.get("percussion_events", [])
    if (
        annotation.get("percussion_annotations_complete") is True
        and PERCUSSION_SILENCE in vocab["percussion"]
    ):
        targets["percussion"][:] = vocab["percussion"][PERCUSSION_SILENCE]
    for event in percussion_events:
        label = str(event.get("type") or event.get("stroke") or "").strip().lower()
        if not label or label not in vocab["percussion"]:
            continue
        event_start = event.get("time", event.get("start"))
        if event_start is None:
            raise ValueError("Each percussion event needs a time or start field.")
        start_time = float(event_start)
        end_value = event.get("end")
        if end_value is None:
            duration = float(event.get("duration", 1.0 / frame_rate))
            end_time = start_time + max(duration, 1.0 / frame_rate)
        else:
            end_time = float(end_value)
        if (
            not np.isfinite(start_time)
            or not np.isfinite(end_time)
            or start_time < 0
            or end_time <= start_time
        ):
            raise ValueError(
                "Percussion event times must be finite, non-negative and end after start."
            )
        start = int(start_time * frame_rate)
        if start >= frames:
            raise ValueError("Percussion event starts outside the recording.")
        end = min(frames, max(start + 1, int(np.ceil(end_time * frame_rate))))
        targets["percussion"][start:end] = vocab["percussion"][label]

    # Timing negatives are valid only when the complete recording was annotated.
    beat_target = np.full(frames, np.nan, dtype=np.float32)
    downbeat_target = np.full(frames, np.nan, dtype=np.float32)
    if annotation.get("rhythm_annotations_complete") is True:
        if "beat_times" not in annotation or "downbeat_times" not in annotation:
            raise ValueError(
                "Complete rhythm annotations require both beat_times and downbeat_times arrays."
            )

        def mark_timestamps(key: str) -> np.ndarray:
            values = [float(value) for value in annotation[key]]
            if not values:
                raise ValueError(f"{key} must contain at least one timestamp.")
            if any(not np.isfinite(value) or value < 0 for value in values):
                raise ValueError(f"{key} must contain finite non-negative timestamps.")
            if any(values[index] >= values[index + 1] for index in range(len(values) - 1)):
                raise ValueError(f"{key} must be strictly increasing and unique.")
            target = np.zeros(frames, dtype=np.float32)
            for timestamp in values:
                center = int(round(timestamp * frame_rate))
                if center >= frames:
                    raise ValueError(f"{key} timestamp {timestamp} exceeds recording duration.")
                target[max(0, center - 1):min(frames, center + 2)] = 1.0
            return target

        beat_times = annotation["beat_times"]
        downbeat_times = annotation["downbeat_times"]
        beat_target = mark_timestamps("beat_times")
        downbeat_target = mark_timestamps("downbeat_times")
        beat_centers = np.asarray(beat_times, dtype=np.float64)
        for downbeat in downbeat_times:
            if np.min(np.abs(beat_centers - float(downbeat))) > 0.08:
                raise ValueError("Every downbeat must correspond to a beat within 80 ms.")

    iqa_label = annotation.get("iqa")
    iqa_target = vocab["iqa"].get(str(iqa_label), IGNORE_INDEX) if iqa_label else IGNORE_INDEX

    # A monophonic lead line is normalized to MIDI semitone units for stable
    # regression (midi cents / 100). Interpolate only inside reviewed points.
    pitch_cents = np.full(frames, np.nan, dtype=np.float32)
    contour = annotation.get("pitch_contour", [])
    points = sorted(
        (
            float(point["time"]),
            float(point["midi_cents"]) / 100.0,
        )
        for point in contour
        if "time" in point and "midi_cents" in point
    )
    if any(not np.isfinite(time) or not np.isfinite(pitch) for time, pitch in points):
        raise ValueError("pitch_contour times and midi_cents must be finite numbers.")
    if any(
        points[index][0] >= points[index + 1][0]
        for index in range(len(points) - 1)
    ):
        raise ValueError("pitch_contour timestamps must be strictly increasing and unique.")
    if len(points) >= 2:
        point_times = np.asarray([point[0] for point in points], dtype=np.float64)
        point_values = np.asarray([point[1] for point in points], dtype=np.float32)
        frame_times = np.arange(frames, dtype=np.float64) / frame_rate
        valid = (frame_times >= point_times[0]) & (frame_times <= point_times[-1])
        pitch_cents[valid] = np.interp(
            frame_times[valid], point_times, point_values
        ).astype(np.float32)
    return targets, int(iqa_target), pitch_cents, beat_target, downbeat_target


def _classification_metrics(
    confusion: np.ndarray,
    labels: dict[str, int],
) -> dict[str, Any]:
    """Compute per-class precision/recall/F1 and support-aware macro scores."""
    matrix = np.asarray(confusion, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square.")
    diagonal = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    precision = np.divide(
        diagonal, predicted, out=np.zeros_like(diagonal), where=predicted > 0
    )
    recall = np.divide(
        diagonal, support, out=np.zeros_like(diagonal), where=support > 0
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    supported = support > 0
    total = int(support.sum())
    accuracy = float(diagonal.sum() / total) if total else None

    per_class = {}
    for name, index in labels.items():
        if index >= len(support):
            continue
        per_class[name] = {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }

    return {
        "accuracy": round(accuracy, 4) if accuracy is not None else None,
        "macro_precision": (
            round(float(precision[supported].mean()), 4)
            if supported.any() else None
        ),
        "macro_recall": (
            round(float(recall[supported].mean()), 4)
            if supported.any() else None
        ),
        "macro_f1": (
            round(float(f1[supported].mean()), 4)
            if supported.any() else None
        ),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def _split_group_indices(
    group_ids: list[str],
    *,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Create mutually exclusive train/validation/test splits by performer/session."""
    if not 0.05 <= validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5).")
    if not 0.05 <= test_fraction < 0.5:
        raise ValueError("test_fraction must be in [0.05, 0.5).")
    if validation_fraction + test_fraction >= 0.8:
        raise ValueError("validation_fraction + test_fraction must be below 0.8.")

    groups = sorted(set(group_ids))
    if len(groups) < 3:
        raise ValueError(
            "At least three independent performer/session groups are required "
            "for train/validation/test evaluation."
        )
    random.Random(seed).shuffle(groups)
    test_count = max(1, round(len(groups) * test_fraction))
    validation_count = max(1, round(len(groups) * validation_fraction))
    if test_count + validation_count >= len(groups):
        raise ValueError(
            "Not enough independent groups for non-empty train/validation/test splits. "
            "Add recordings from more performers/sessions or reduce the holdout fractions."
        )
    test_groups = set(groups[:test_count])
    validation_groups = set(groups[test_count:test_count + validation_count])
    train_groups = set(groups[test_count + validation_count:])

    train_indices = [i for i, group in enumerate(group_ids) if group in train_groups]
    validation_indices = [i for i, group in enumerate(group_ids) if group in validation_groups]
    test_indices = [i for i, group in enumerate(group_ids) if group in test_groups]
    return train_indices, validation_indices, test_indices


def train_model(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    epochs: int = 30,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.15,
    seed: int = 42,
    hidden_channels: int = 128,
    commercial_use: bool = False,
) -> dict[str, Any]:
    """Train a v5 Arabic model and report one untouched group-disjoint test split."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "Model training requires PyTorch. Install midi-transformer[arabic-ml]."
        ) from exc

    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if not 0.05 <= validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5).")

    manifest, rows = _read_manifest(manifest_path)
    annotations = [_read_annotation(row["_annotation_path"]) for row in rows]
    report = validate_training_manifest(manifest, commercial_use=commercial_use)
    if report["independent_groups"] < 3:
        raise ValueError(
            "At least three independent group_id values are needed for train/validation/test."
        )

    features = [np.asarray(np.load(row["_feature_path"]), dtype=np.float32) for row in rows]
    feature_dim = int(features[0].shape[1])
    for index, array in enumerate(features):
        if array.ndim != 2 or not array.shape[0] or array.shape[1] != feature_dim:
            raise ValueError(f"Invalid feature matrix in recording {index}.")
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite audio features in recording {index}.")

    # Split at performer/session level before building the vocabulary.
    # Validation selects the checkpoint; test is not used until the final report.
    group_ids = [
        row.get("group_id") or row.get("recording_id") or Path(row["_feature_path"]).stem
        for row in rows
    ]
    train_ids, val_ids, test_ids = _split_group_indices(
        group_ids,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    vocab, unseen_validation_labels = _training_vocabulary(
        annotations, train_ids, val_ids
    )
    _, unseen_test_labels = _training_vocabulary(
        annotations, train_ids, test_ids
    )

    feature_configs = {
        (
            int(annotation.get("sample_rate", 22050)),
            int(annotation.get("hop_length", 512)),
        )
        for annotation in annotations
    }
    if len(feature_configs) != 1:
        raise ValueError(
            "All annotation files must use the same sample_rate and hop_length. "
            "Re-extract features or correct the annotation metadata."
        )
    sample_rate, hop_length = next(iter(feature_configs))
    if sample_rate <= 0 or hop_length <= 0:
        raise ValueError("sample_rate and hop_length must be positive.")
    frame_rate = sample_rate / hop_length
    prepared = [
        _make_targets(annotation, len(array), frame_rate, vocab)
        for annotation, array in zip(annotations, features)
    ]
    # Only labels supplied by training groups may declare a learned output head
    # supervised. Validation-only labels never enable an untrained inference head.
    pitch_cents_supervised = any(np.isfinite(prepared[i][2]).any() for i in train_ids)
    beat_supervised = any(np.isfinite(prepared[i][3]).any() for i in train_ids)
    downbeat_supervised = any(np.isfinite(prepared[i][4]).any() for i in train_ids)
    percussion_supervised = any(
        np.any(prepared[i][0]["percussion"] != IGNORE_INDEX) for i in train_ids
    )

    from midi_transformer.arabic_model import ArabicSequenceModel

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ArabicSequenceModel(
        feature_dim,
        maqam_classes=len(vocab["maqam"]),
        jins_classes=len(vocab["jins"]),
        ornament_classes=len(vocab["ornament"]),
        modulation_classes=len(vocab["modulation"]),
        percussion_classes=len(vocab["percussion"]),
        iqa_classes=len(vocab["iqa"]),
        hidden_channels=hidden_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    pitch_loss_fn = nn.SmoothL1Loss()

    def collate(indices):
        lengths = [len(features[i]) for i in indices]
        max_frames = max(lengths)
        x = np.zeros((len(indices), max_frames, feature_dim), dtype=np.float32)
        y = {
            task: np.full((len(indices), max_frames), IGNORE_INDEX, dtype=np.int64)
            for task in TASKS
        }
        rhythm = np.full(len(indices), IGNORE_INDEX, dtype=np.int64)
        pitch = np.full((len(indices), max_frames), np.nan, dtype=np.float32)
        beat = np.full((len(indices), max_frames), np.nan, dtype=np.float32)
        downbeat = np.full((len(indices), max_frames), np.nan, dtype=np.float32)
        for batch_index, source_index in enumerate(indices):
            length = lengths[batch_index]
            x[batch_index, :length] = features[source_index]
            targets, iqa, pitch_target, beat_target, downbeat_target = prepared[source_index]
            for task in TASKS:
                y[task][batch_index, :length] = targets[task]
            rhythm[batch_index] = iqa
            pitch[batch_index, :length] = pitch_target
            beat[batch_index, :length] = beat_target
            downbeat[batch_index, :length] = downbeat_target
        return (
            torch.from_numpy(x).to(device),
            {task: torch.from_numpy(value).to(device) for task, value in y.items()},
            torch.from_numpy(rhythm).to(device),
            torch.from_numpy(pitch).to(device),
            torch.from_numpy(beat).to(device),
            torch.from_numpy(downbeat).to(device),
            torch.tensor(lengths, device=device),
        )

    def run_epoch(indices, training):
        model.train(training)
        shuffled = list(indices)
        if training:
            random.Random(seed + len(history)).shuffle(shuffled)
        total_loss, batches = 0.0, 0
        confusion = {
            task: np.zeros((max(1, len(vocab[task])), max(1, len(vocab[task]))), dtype=np.int64)
            for task in (*TASKS, "iqa")
        }
        timing_confusion = {
            task: np.zeros((2, 2), dtype=np.int64)
            for task in ("beat", "downbeat")
        }
        pitch_abs_error, pitch_value_count = 0.0, 0
        for start in range(0, len(shuffled), batch_size):
            batch_ids = shuffled[start:start + batch_size]
            x, targets, rhythm, pitch_target, beat_target, downbeat_target, lengths = collate(batch_ids)
            with torch.set_grad_enabled(training):
                predictions = model(x, lengths=lengths)
                losses = []
                for task in TASKS:
                    expected = targets[task]
                    valid = expected != IGNORE_INDEX
                    if torch.any(valid):
                        logits = predictions[task].reshape(-1, predictions[task].shape[-1])
                        losses.append(loss_fn(logits, expected.reshape(-1)))
                        guess = predictions[task].argmax(dim=-1)
                        class_count = predictions[task].shape[-1]
                        encoded = (
                            expected[valid] * class_count + guess[valid]
                        ).detach().cpu().numpy()
                        confusion[task] += np.bincount(
                            encoded, minlength=class_count * class_count
                        ).reshape(class_count, class_count)
                valid_pitch = torch.isfinite(pitch_target)
                if torch.any(valid_pitch):
                    pitch_prediction = predictions["pitch_midi"]
                    losses.append(pitch_loss_fn(
                        pitch_prediction[valid_pitch], pitch_target[valid_pitch]
                    ))
                    pitch_abs_error += float(
                        (pitch_prediction[valid_pitch] - pitch_target[valid_pitch]).abs().sum().item()
                    )
                    pitch_value_count += int(valid_pitch.sum().item())
                for task, target in (("beat", beat_target), ("downbeat", downbeat_target)):
                    valid_timing = torch.isfinite(target)
                    if torch.any(valid_timing):
                        logits = predictions[task]
                        expected = target[valid_timing]
                        positive = expected.sum().clamp_min(1.0)
                        negative = (expected.numel() - expected.sum()).clamp_min(1.0)
                        pos_weight = (negative / positive).clamp(min=1.0, max=30.0)
                        losses.append(
                            nn.functional.binary_cross_entropy_with_logits(
                                logits[valid_timing], expected, pos_weight=pos_weight
                            )
                        )
                        predicted = logits[valid_timing] >= 0.0
                        truth = expected >= 0.5
                        encoded = (truth.long() * 2 + predicted.long()).detach().cpu().numpy()
                        timing_confusion[task] += np.bincount(
                            encoded, minlength=4
                        ).reshape(2, 2)
                valid_iqa = rhythm != IGNORE_INDEX
                if torch.any(valid_iqa):
                    losses.append(loss_fn(predictions["iqa"], rhythm))
                    guess = predictions["iqa"].argmax(dim=-1)
                    class_count = predictions["iqa"].shape[-1]
                    encoded = (
                        rhythm[valid_iqa] * class_count + guess[valid_iqa]
                    ).detach().cpu().numpy()
                    confusion["iqa"] += np.bincount(
                        encoded, minlength=class_count * class_count
                    ).reshape(class_count, class_count)
                if not losses:
                    # A corpus can contain unannotated recordings alongside
                    # fully reviewed examples. Never invent labels for them.
                    continue
                loss = torch.stack(losses).sum()
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            total_loss += float(loss.detach().cpu())
            batches += 1
        scores = {
            task: _classification_metrics(confusion[task], vocab[task])
            for task in (*TASKS, "iqa")
        }
        scores["pitch_cents_mae"] = (
            round(100.0 * pitch_abs_error / pitch_value_count, 2)
            if pitch_value_count else None
        )
        scores["beat_timing"] = _classification_metrics(
            timing_confusion["beat"], {"no_beat": 0, "beat": 1}
        ) if beat_supervised else None
        scores["downbeat_timing"] = _classification_metrics(
            timing_confusion["downbeat"], {"no_downbeat": 0, "downbeat": 1}
        ) if downbeat_supervised else None
        if batches == 0:
            raise ValueError(
                "This split contains no usable supervised annotations for the configured tasks."
            )
        return total_loss / batches, scores

    history = []
    best_validation_loss = float("inf")
    best_weights = None
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(train_ids, True)
        validation_loss, validation_accuracy = run_epoch(val_ids, False)
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "validation_loss": round(validation_loss, 5),
            "train_accuracy": train_accuracy,
            "validation_accuracy": validation_accuracy,
        })
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_weights = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    # Restore the best validation-selected weights before the final untouched test.
    if best_weights is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_weights)
    try:
        test_loss, test_metrics = run_epoch(test_ids, False)
    except ValueError as exc:
        if "no usable supervised annotations" not in str(exc):
            raise
        test_loss, test_metrics = None, None

    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "amid-arabic-sequence-v5",
            "feature_dim": feature_dim,
            "hidden_channels": hidden_channels,
            "labels": vocab,
            "unseen_validation_labels": unseen_validation_labels,
            "provenance": report["provenance"],
            "pitch_cents_supervised": pitch_cents_supervised,
            "beat_supervised": beat_supervised,
            "downbeat_supervised": downbeat_supervised,
            "percussion_supervised": percussion_supervised,
            "state_dict": best_weights,
            "best_validation_loss": best_validation_loss,
            "test_loss": round(test_loss, 5) if test_loss is not None else None,
            "test_metrics": test_metrics,
            "unseen_test_labels": unseen_test_labels,
            "history": history,
            "train_recordings": len(train_ids),
            "validation_recordings": len(val_ids),
            "test_recordings": len(test_ids),
            "test_groups": sorted(set(group_ids[i] for i in test_ids)),
            "feature_config": {
                "sample_rate": sample_rate,
                "hop_length": hop_length,
                "bins_per_octave": 36,
                "octaves": 5,
            },
        },
        destination,
    )
    return {
        "model_path": str(destination),
        "device": str(device),
        "train_recordings": len(train_ids),
        "validation_recordings": len(val_ids),
        "test_recordings": len(test_ids),
        "test_loss": round(test_loss, 5) if test_loss is not None else None,
        "test_metrics": test_metrics,
        "best_validation_loss": round(best_validation_loss, 5),
        "history": history,
        "labels": vocab,
        "unseen_validation_labels": unseen_validation_labels,
        "unseen_test_labels": unseen_test_labels,
        "provenance": report["provenance"],
    }
