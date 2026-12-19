"""Audio transcription orchestration using Spotify Basic Pitch."""

from __future__ import annotations

from pathlib import Path

from midi_transformer.midi_writer import write_midi_with_scale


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
) -> Path:
    """Transcribe an audio file to MIDI.

    Basic Pitch is loaded lazily so maqam/MIDI utilities can be used without
    installing the large machine-learning stack.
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

    try:
        from basic_pitch.inference import predict
    except ImportError as exc:
        raise RuntimeError(
            "The audio transcription engine is not installed. Run: "
            "python -m pip install 'midi-transformer[transcription]'"
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    _, midi_data, _ = predict(
        str(source),
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=minimum_note_length_ms,
        multiple_pitch_bends=True,
    )

    if not any(instrument.notes for instrument in midi_data.instruments):
        raise ValueError(
            "No pitched notes were detected. Try a cleaner recording or adjust "
            "the onset/frame thresholds."
        )

    if scale_name:
        return write_midi_with_scale(
            midi_data,
            destination,
            scale_name=scale_name,
            tonic=tonic,
        )

    midi_data.write(str(destination))
    return destination
