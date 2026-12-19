"""Optional heuristic drum transcription.

This frequency/onset classifier is a transparent baseline, not a neural
instrument recognizer. It works best on an isolated percussion/drum stem.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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
        low / total, low_mid / total, mid / total, high / total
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

    harmonic, percussive = librosa.effects.hpss(audio)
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
        band_energy = [
            float(np.mean(spectrum[mask, start:end] ** 2))
            if np.any(mask) else 0.0
            for mask in band_masks
        ]
        label = _classify_spectral_frame(*band_energy, style)
        note, pretty_label = kit[label]
        time_seconds = float(librosa.frames_to_time(frame, sr=sample_rate, hop_length=512))

        if time_seconds - last_time < 0.055:
            continue
        strength = float(onset_env[frame]) if frame < len(onset_env) else 0.0
        velocity = max(35, min(127, round(45 + 82 * min(1.0, strength / max(sensitivity, 1e-6)))))
        hits.append(DrumHit(time_seconds, note, velocity, pretty_label))
        last_time = time_seconds

    return hits


def hits_to_pretty_midi(hits: list[DrumHit]) -> Any:
    """Convert detected hits into a PrettyMIDI percussion instrument."""
    try:
        import pretty_midi
    except ImportError as exc:
        raise RuntimeError("Install Basic Pitch to add pretty_midi support.") from exc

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
