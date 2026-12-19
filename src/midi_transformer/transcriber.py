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
    scale_name: str | None = "auto",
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
    auto_analysis: bool = True,
    analysis_report_path: str | Path | None = None,
    arabic_model_path: str | Path | None = None,
) -> Path:
    """Transcribe audio and, by default, write an automatic analysis sidecar.

    Automatic maqam analysis preserves notes and pitch bends. Explicit scale
    selection is destructive. Rhythm/iqa' output is a ranked DSP estimate,
    not a trained classifier.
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

    maqam_result = None
    if scale_name == "auto":
        try:
            from midi_transformer.maqam_analysis import detect_midi_maqam
            candidate = detect_midi_maqam(midi_data)
            maqam_result = candidate.to_dict()
            print(
                f"AMID maqam estimate: {candidate.name} on {candidate.tonic} "
                f"(template fit {candidate.score:.0%}; heuristic ranking)."
            )
        except (ImportError, ValueError) as exc:
            print(f"amid: warning: automatic maqam analysis unavailable: {exc}")

    if scale_name and scale_name != "auto":
        write_midi_with_scale(
            midi_data,
            destination,
            scale_name=scale_name,
            tonic=tonic,
        )
    else:
        # Keep Basic Pitch notes and expressive pitch-bend curves unchanged.
        destination.parent.mkdir(parents=True, exist_ok=True)
        midi_data.write(str(destination))

    if auto_analysis:
        report: dict[str, Any] = {
            "schema_version": 1,
            "midi_file": destination.name,
            "maqam": maqam_result,
            "tracks": [
                {
                    "name": str(getattr(instrument, "name", "") or "Untitled"),
                    "program": int(getattr(instrument, "program", 0)),
                    "is_drum": bool(getattr(instrument, "is_drum", False)),
                    "notes": len(getattr(instrument, "notes", [])),
                    "pitch_bend_events": len(getattr(instrument, "pitch_bends", [])),
                }
                for instrument in midi_data.instruments
            ],
            "total_notes": sum(len(instrument.notes) for instrument in midi_data.instruments),
            "total_pitch_bend_events": sum(
                len(getattr(instrument, "pitch_bends", []))
                for instrument in midi_data.instruments
            ),
        }
        try:
            from midi_transformer.audio_analysis import analyze_audio_file
            rhythm = analyze_audio_file(source)
            report["rhythm"] = rhythm
            if rhythm.get("tempo_bpm") is not None:
                print(f"AMID tempo estimate: {rhythm['tempo_bpm']:.1f} BPM.")
            if rhythm.get("iqa_candidates"):
                best = rhythm["iqa_candidates"][0]
                print(
                    f"AMID iqa' candidate: {best['name']} "
                    f"(similarity {best['score']:.0%}; heuristic ranking)."
                )
        except Exception as exc:
            report["rhythm_analysis_error"] = str(exc)
            print(
                "amid: warning: tempo/iqa' analysis could not run; "
                "install midi-transformer[analysis] to enable it.",
                file=__import__("sys").stderr,
            )

        if arabic_model_path:
            try:
                from midi_transformer.model_inference import analyze_with_trained_model
                report["arabic_model"] = analyze_with_trained_model(source, arabic_model_path)
            except Exception as exc:
                report["arabic_model_error"] = str(exc)
                print(f"amid: warning: trained Arabic model inference failed: {exc}", file=__import__("sys").stderr)

        from midi_transformer.audio_analysis import write_analysis_report
        report_path = (
            Path(analysis_report_path).expanduser()
            if analysis_report_path
            else destination.with_suffix(".analysis.json")
        )
        write_analysis_report(report, report_path)
        print(f"Analysis report: {report_path}")

    return destination
