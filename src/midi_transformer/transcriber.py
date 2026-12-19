"""Audio transcription orchestration with optional stem and drum processing."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from midi_transformer.midi_writer import write_midi_with_scale


STEM_PROGRAMS = {
    "vocals": 53,  # Voice Oohs
    "bass": 32,    # Acoustic Bass
    "guitar": 24,  # Nylon Guitar
    "piano": 0,    # Acoustic Grand Piano
    "other": 0,    # Neutral editable placeholder
}


def _basic_pitch_predict(audio_path: Path, **options: Any):
    try:
        from basic_pitch.inference import predict
    except ImportError as exc:
        raise RuntimeError(
            "The transcription engine is optional. Install it with: "
            "python -m pip install 'midi-transformer[transcription]'"
        ) from exc

    _, midi_data, _ = predict(
        str(audio_path),
        onset_threshold=options["onset_threshold"],
        frame_threshold=options["frame_threshold"],
        minimum_note_length=options["minimum_note_length_ms"],
        multiple_pitch_bends=True,
    )
    return midi_data


def _append_stem(combined: Any, stem_midi: Any, stem_name: str) -> None:
    for source_instrument in stem_midi.instruments:
        if not source_instrument.notes:
            continue
        source_instrument.program = STEM_PROGRAMS.get(stem_name, source_instrument.program)
        source_instrument.name = (
            f"{stem_name.title()} - {source_instrument.name or 'Transcribed'}"
        )
        combined.instruments.append(source_instrument)


def transcribe_audio(
    input_path: str | Path,
    output_path: str | Path,
    *,
    scale_name: str | None = None,
    tonic: str = "C",
    minimum_note_length_ms: float = 80.0,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    overwrite: bool = False,
    separate: bool = False,
    include_drums: bool = False,
    drum_style: str = "western",
    demucs_model: str = "htdemucs",
    separation_device: str | None = None,
    drum_engine: str = "auto",
) -> Path:
    """Transcribe a song into MIDI with optional stem separation and drum mapping.

    The automatic maqam mode ranks likely templates but keeps the original MIDI
    pitch bends and ornaments. An explicitly selected maqam constrains notes to
    that template, which is a destructive editing operation.
    """
    source = Path(input_path).expanduser()
    destination = Path(output_path).expanduser()

    if not source.is_file():
        raise FileNotFoundError(f"Input audio file does not exist: {source}")
    if destination.suffix.lower() not in {".mid", ".midi"}:
        raise ValueError("Output file must use the .mid or .midi extension.")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {destination}. Use --force to replace it."
        )
    if minimum_note_length_ms <= 0:
        raise ValueError("Minimum note length must be greater than zero.")
    if not 0 < onset_threshold <= 1 or not 0 < frame_threshold <= 1:
        raise ValueError("Onset and frame thresholds must be in the range (0, 1].")
    if drum_style not in {"western", "arabic"}:
        raise ValueError("drum_style must be either 'western' or 'arabic'.")

    if scale_name and scale_name != "auto":
        from midi_transformer.maqam import get_scale, normalize_tonic
        get_scale(scale_name)
        normalize_tonic(tonic)

    options = {
        "onset_threshold": onset_threshold,
        "frame_threshold": frame_threshold,
        "minimum_note_length_ms": minimum_note_length_ms,
    }

    if separate:
        try:
            import pretty_midi
        except ImportError as exc:
            raise RuntimeError(
                "Stem-based conversion requires pretty_midi. Install "
                "'midi-transformer[full]'."
            ) from exc

        from midi_transformer.separation import separate_audio

        with TemporaryDirectory(prefix="amid-stems-") as temporary_dir:
            stems = separate_audio(
                source,
                temporary_dir,
                model=demucs_model,
                device=separation_device,
            )
            combined = pretty_midi.PrettyMIDI()
            for stem_name in ("vocals", "bass", "guitar", "piano", "other"):
                stem_path = stems.get(stem_name)
                if stem_path:
                    _append_stem(
                        combined,
                        _basic_pitch_predict(stem_path, **options),
                        stem_name,
                    )

            if include_drums and "drums" in stems:
                from midi_transformer.drums import transcribe_drum_track
                drum_instrument = transcribe_drum_track(
                    stems["drums"], style=drum_style, engine=drum_engine, full_song=False
                )
                if drum_instrument:
                    combined.instruments.append(drum_instrument)

            midi_data = combined
    else:
        midi_data = _basic_pitch_predict(source, **options)
        if include_drums:
            from midi_transformer.drums import transcribe_drum_track
            drum_instrument = transcribe_drum_track(
                source, style=drum_style, engine=drum_engine, full_song=True
            )
            if drum_instrument:
                midi_data.instruments.append(drum_instrument)

    if not any(instrument.notes for instrument in midi_data.instruments):
        raise ValueError(
            "No notes were detected. Try a cleaner recording, enable --separate, "
            "or adjust onset/frame thresholds."
        )

    if scale_name == "auto":
        from midi_transformer.maqam_analysis import detect_midi_maqam
        candidate = detect_midi_maqam(midi_data)
        print(
            f"AMID maqam estimate: {candidate.name} on {candidate.tonic} "
            f"(template fit {candidate.score:.0%}; heuristic, not certainty)."
        )
        # Preserve pitch bend and expressive ornaments: auto-detection does not retune.
        destination.parent.mkdir(parents=True, exist_ok=True)
        midi_data.write(str(destination))
        return destination

    if scale_name:
        return write_midi_with_scale(
            midi_data,
            destination,
            scale_name=scale_name,
            tonic=tonic,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    midi_data.write(str(destination))
    return destination
