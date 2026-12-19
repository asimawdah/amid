"""Optional percussion transcription engines.

The built-in classifier is a lightweight DSP fallback. DrumScript can be used
as a dedicated drum transcription backend when installed; its current release
is alpha, so its result should also be checked by ear.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


@dataclass(frozen=True)
class DrumHit:
    time: float
    midi_note: int
    velocity: int
    label: str


WESTERN_KIT = {
    "kick": (36, "Bass Drum"),
    "snare": (38, "Acoustic Snare"),
    "closed_hat": (42, "Closed Hi-Hat"),
    "open_hat": (46, "Open Hi-Hat"),
    "low_tom": (45, "Low Tom"),
    "crash": (49, "Crash Cymbal"),
}

ARABIC_KIT = {
    "dum": (64, "Low Conga / Dum"),
    "tak": (63, "Open High Conga / Tak"),
    "slap": (62, "Mute High Conga / Slap"),
    "riq": (54, "Tambourine / Riq"),
    "shaker": (70, "Maracas / Shaker"),
    "kick": (36, "Bass Drum"),
}


def _classify_spectral_frame(low: float, low_mid: float, mid: float, high: float, style: str):
    total = max(1e-12, low + low_mid + mid + high)
    low_r, low_mid_r, mid_r, high_r = (
        value / total for value in (low, low_mid, mid, high)
    )

    if low_r > 0.42:
        return "kick" if style == "western" else "dum"
    if high_r > 0.48 and high_r > mid_r * 1.25:
        return "crash" if style == "western" else "riq"
    if style == "arabic":
        if mid_r > 0.5 and low_mid_r > 0.2:
            return "slap"
        if mid_r > high_r:
            return "tak"
        return "shaker"
    if high_r > 0.3:
        return "closed_hat"
    if low_mid_r > 0.28 and mid_r > 0.2:
        return "low_tom"
    return "snare"


def transcribe_drum_audio(
    input_path: str | Path,
    *,
    style: str = "western",
    sensitivity: float = 0.55,
) -> list[DrumHit]:
    """Detect percussion onsets and map them to General MIDI percussion notes."""
    if style not in {"western", "arabic"}:
        raise ValueError("style must be either 'western' or 'arabic'.")
    if not 0 < sensitivity < 1:
        raise ValueError("sensitivity must be between 0 and 1.")

    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Drum analysis is optional. Install it with: "
            "python -m pip install 'midi-transformer[analysis]'"
        ) from exc

    source = Path(input_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Drum audio file does not exist: {source}")

    audio, sample_rate = librosa.load(str(source), sr=22050, mono=True)
    if audio.size == 0:
        raise ValueError("The drum audio file is empty.")

    _, percussive = librosa.effects.hpss(audio)
    onset_env = librosa.onset.onset_strength(y=percussive, sr=sample_rate)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sample_rate,
        backtrack=False,
        units="frames",
    )
    if len(onset_frames) == 0:
        return []

    spectrum = np.abs(librosa.stft(percussive, n_fft=2048, hop_length=512))
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=2048)
    band_masks = (
        (frequencies >= 35) & (frequencies < 120),
        (frequencies >= 120) & (frequencies < 500),
        (frequencies >= 500) & (frequencies < 4000),
        frequencies >= 4000,
    )

    kit = ARABIC_KIT if style == "arabic" else WESTERN_KIT
    hits: list[DrumHit] = []
    last_time = -1.0

    for frame in onset_frames:
        frame = int(frame)
        start = max(0, frame - 1)
        end = min(spectrum.shape[1], frame + 5)
        if end <= start:
            continue
        energies = [
            float(np.mean(spectrum[mask, start:end] ** 2)) if np.any(mask) else 0.0
            for mask in band_masks
        ]
        label = _classify_spectral_frame(*energies, style)
        note, pretty_label = kit[label]
        time_seconds = float(
            librosa.frames_to_time(frame, sr=sample_rate, hop_length=512)
        )
        if time_seconds - last_time < 0.055:
            continue
        strength = float(onset_env[frame]) if frame < len(onset_env) else 0.0
        velocity = max(
            35,
            min(127, round(45 + 82 * min(1.0, strength / max(sensitivity, 1e-6)))),
        )
        hits.append(DrumHit(time_seconds, note, velocity, pretty_label))
        last_time = time_seconds

    return hits


def hits_to_pretty_midi(hits: list[DrumHit]) -> Any:
    """Convert locally detected hits into a PrettyMIDI percussion instrument."""
    try:
        import pretty_midi
    except ImportError as exc:
        raise RuntimeError("Install pretty_midi to create percussion tracks.") from exc

    instrument = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    for hit in hits:
        instrument.notes.append(
            pretty_midi.Note(
                velocity=hit.velocity,
                pitch=hit.midi_note,
                start=hit.time,
                end=hit.time + 0.08,
            )
        )
    return instrument


def transcribe_drum_track(
    input_path: str | Path,
    *,
    style: str = "western",
    engine: str = "auto",
    full_song: bool = False,
) -> Any | None:
    """Return one PrettyMIDI drum instrument using DrumScript or the DSP fallback.

    DrumScript is used for Western kit transcription when available. The local
    Arabic kit mapping remains the default for Arabic percussion because DrumScript
    currently targets conventional drum-set classes rather than darbuka/riq.
    """
    if engine not in {"auto", "drumscript", "heuristic"}:
        raise ValueError("engine must be auto, drumscript, or heuristic.")

    if style == "arabic" and engine == "drumscript":
        raise ValueError(
            "The DrumScript backend is tuned for conventional drum kits; "
            "use engine='auto' or 'heuristic' for Arabic percussion mapping."
        )

    if style == "western" and engine in {"auto", "drumscript"}:
        try:
            import drumscript
            import pretty_midi

            with TemporaryDirectory(prefix="amid-drumscript-") as temporary_dir:
                result = drumscript.transcribe(
                    str(input_path),
                    full_song=full_song,
                    output_dir=temporary_dir,
                    output_filename="amid_drums",
                    midi_only=True,
                )
                midi_path = result.get("midi_path") if hasattr(result, "get") else None
                if not midi_path or not Path(midi_path).is_file():
                    raise RuntimeError("DrumScript did not return a readable MIDI output.")
                drum_midi = pretty_midi.PrettyMIDI(str(midi_path))
                drum_instruments = [
                    instrument for instrument in drum_midi.instruments
                    if instrument.notes
                ]
                if not drum_instruments:
                    raise RuntimeError("DrumScript returned an empty drum MIDI file.")
                combined = pretty_midi.Instrument(
                    program=0, is_drum=True, name="DrumScript percussion"
                )
                for instrument in drum_instruments:
                    combined.notes.extend(instrument.notes)
                return combined
        except ImportError:
            if engine == "drumscript":
                raise RuntimeError(
                    "DrumScript is not installed. Install it with: "
                    "python -m pip install 'midi-transformer[drums]'."
                )
        except Exception as exc:
            if engine == "drumscript":
                raise RuntimeError(f"DrumScript transcription failed: {exc}") from exc

    hits = transcribe_drum_audio(input_path, style=style)
    return hits_to_pretty_midi(hits) if hits else None
