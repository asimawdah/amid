# AMID — Audio to MIDI

**AMID** is a Python audio-to-MIDI transcription toolkit with optional source separation, percussion transcription, quarter-tone MIDI export, and Arabic maqam analysis.

It is designed as a modular foundation for Western and Arabic recordings. It is not yet a universal or lossless music transcription system: dense commercial mixes, overlapping instruments, vocals, microtonal ornaments, and regional rhythmic styles still require testing and refinement.

## What it does

- Convert audio recordings to editable Standard MIDI files using [Spotify Basic Pitch](https://github.com/spotify/basic-pitch).
- Optionally separate a full mix into vocals, drums, bass, and accompaniment using [Demucs](https://github.com/facebookresearch/demucs).
- Support the Demucs six-source model when selected, including separate guitar and piano stems where that model provides them.
- Transcribe separated pitched stems independently, then combine them into named MIDI tracks.
- Add a separate percussion track using [DrumScript](https://drumscript.github.io/DrumScript/latest/) for Western drum kits when installed, or the built-in DSP fallback.
- Use an alternate approximate General MIDI mapping for Arabic percussion such as dum, tak, slap, riq, and shaker.
- Analyze a MIDI transcription and rank likely maqam/scale templates.
- Represent quarter-tone tuning with MIDI Pitch Bend instead of rounding every microtone to an equal-tempered semitone.

Basic Pitch supports polyphonic, instrument-agnostic transcription and pitch-bend detection, but its own project documentation says it works best on one instrument at a time. The optional separation pipeline is intended to reduce that problem by transcribing stems independently.

## Installation

Python 3.10 or 3.11 is supported by this initial package configuration.

### Full installation

This installs the transcription model, source separation, audio analysis, and the optional drum transcription backend:

~~~bash
git clone https://github.com/asimawdah/midi-transformer.git
cd midi-transformer
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[full]"
~~~

For a lighter install, choose only the components you need:

~~~bash
python -m pip install -e ".[transcription]"
python -m pip install -e ".[separation]"
python -m pip install -e ".[analysis]"
python -m pip install -e ".[drums]"
~~~

Demucs downloads its selected pretrained model on first use. Separation can be CPU- or GPU-intensive and may need substantial memory.

## CLI

The command is named **amid**.

### Basic conversion

~~~bash
amid song.mp3 song.mid
~~~

The direct form is an alias for amid convert.

### Automatic maqam analysis

~~~bash
amid song.mp3 song.mid --maqam auto
amid analyze song.mid --top 8
~~~

--maqam auto ranks likely templates from the transcription and prints the top match. It deliberately keeps the original MIDI notes and pitch bends; it does not automatically retune the song to the guessed scale. This preserves expressive slides and ornaments.

### Constrain notes to a selected maqam

~~~bash
amid song.mp3 song-rast.mid --maqam rast --tonic C
amid song.mp3 song-bayati.mid --maqam bayati --tonic D
amid song.mp3 song-nahawand.mid --maqam nahawand --tonic A
~~~

Quarter-tone tonic spellings are supported, for example:

~~~bash
amid song.mp3 song.mid --maqam sikah --tonic E-half-flat
~~~

An explicit maqam constrains the detected note pitches to the selected pitch collection. This is a destructive correction step and does not currently preserve the original per-note expressive pitch-bend curves. Keep an unmodified export as a reference.

### Separate the mix and transcribe the stems

~~~bash
amid convert song.mp3 song-separated.mid --separate
~~~

Add a drum track:

~~~bash
amid convert song.mp3 song-full.mid --separate --drums
~~~

Select an Arabic percussion mapping:

~~~bash
amid convert arabic-song.mp3 arabic-song.mid --separate --drums --drum-style arabic
~~~

Use Demucs' six-source model to request guitar and piano stems where supported:

~~~bash
amid convert song.mp3 song-6-stems.mid --separate --demucs-model htdemucs_6s
~~~

For a Western drum kit, --drum-engine auto uses DrumScript when installed and falls back to AMID's DSP classifier. --drum-engine heuristic forces the built-in fallback. --drum-engine drumscript requires DrumScript. The Arabic mapping uses the built-in classifier because conventional drum-kit labels do not adequately describe darbuka/riq techniques.

### Other commands

~~~bash
amid separate song.mp3 --output-dir ./stems
amid maqamat
amid --help
amid --version
~~~

Use --force to overwrite an existing MIDI file.

## Built-in pitch collections

The profiles below are simplified octave templates, not a complete list of every regional maqam, jins, or performance variant.

| Arabic maqam templates | Western scale templates |
| --- | --- |
| Rast | Major |
| Bayati | Minor |
| Hijaz | Harmonic Minor |
| Nahawand | Melodic Minor |
| Kurd | |
| Ajam | |
| Saba | |
| Sikah | |
| Huzam | |
| Jiharkah | |
| Nikriz | |
| Nawa Athar | |
| Lami | |

The tonic can be specified in semitone or quarter-tone spellings. The pitch templates use quarter-tone steps internally. Real maqam practice can use different ascending and descending forms, different ajnas in different registers, modulation, ornamentation, and regional tuning.

## Python API

~~~python
from midi_transformer.transcriber import transcribe_audio
from midi_transformer.maqam_analysis import analyze_midi_data
import pretty_midi

# Basic conversion
transcribe_audio("song.mp3", "song.mid")

# Split a mixed recording, then make independent pitched tracks and percussion
transcribe_audio(
    "arabic-song.mp3",
    "arabic-song.mid",
    separate=True,
    include_drums=True,
    drum_style="arabic",
)

# Explicit scale constraint with quarter-tone support
transcribe_audio(
    "arabic-song.wav",
    "arabic-nahawand.mid",
    scale_name="nahawand",
    tonic="A",
)

# Rank likely maqamat from an existing MIDI file
midi_data = pretty_midi.PrettyMIDI("song.mid")
candidates = analyze_midi_data(midi_data, top_n=5)
for candidate in candidates:
    print(candidate.name, candidate.tonic, candidate.score)
~~~

## Current limitations and honest scope

- **No converter can promise perfect transcription of every song.** Audio-to-MIDI is an estimation problem, and results depend on arrangement, recording quality, instrument overlap, effects, and tuning.
- **Basic Pitch is not a source separator.** It works best when one instrument dominates a recording. Demucs can reduce overlap but stems may still contain bleed, and the accompaniment stem can contain several instruments.
- **Six-stem separation is model-dependent.** The optional Demucs six-source model adds guitar and piano stems, but separation artifacts and leakage are possible.
- **Percussion is an evolving part of the project.** DrumScript 0.4.x is currently alpha. The built-in classifier is a transparent onset/frequency heuristic, not a trained universal drum recognizer. Arabic kit note mappings are approximations to available MIDI percussion sounds, not a universal darbuka/riq standard.
- **Automatic maqam recognition is heuristic.** Current ranking uses duration-weighted pitch-class fit. It does not yet model melodic direction, jins transitions, modulation, phrase endings, regional intonation, or instrument-specific ornaments.
- **Maqam templates are simplified.** A fixed scale is not enough to represent every performance of a maqam. Musicologist-reviewed reference recordings and labeled datasets are needed for broader coverage.
- **Explicit scale correction is destructive.** It currently maps note events to a fixed scale pitch and does not retain the original pitch-bend curve. Automatic analysis leaves the original MIDI unchanged.
- **The quarter-tone MIDI writer uses pitch-bend channels.** Standard MIDI 1.0 has a finite number of channels, so very complex simultaneous microtonal tunings may exceed the available melodic channels.

## Development

~~~bash
python -m pip install -e ".[dev]"
python -m pytest
~~~

For better validation, test with clean monophonic sources, polyphonic single-instrument recordings, separated stems, multi-instrument mixes, and Arabic recordings with documented maqam, tonic, rhythmic cycle, and microtonal reference notes. Do not use only synthetic note sequences to judge real-world transcription quality.

## References

- [Spotify Basic Pitch](https://github.com/spotify/basic-pitch)
- [Demucs](https://github.com/facebookresearch/demucs)
- [DrumScript documentation](https://drumscript.github.io/DrumScript/latest/)
