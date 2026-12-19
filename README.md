# MIDI Transformer

Audio-to-MIDI transcription in Python, with an optional maqam-aware export path for Arabic music and quarter-tone notes.

## Current approach

The transcription engine is [Spotify Basic Pitch](https://github.com/spotify/basic-pitch), a lightweight neural audio-to-MIDI model. It supports polyphonic note transcription and pitch-bend detection. It generally works best on recordings dominated by one instrument.

Python is used because its audio and music-information-retrieval ecosystem is substantially stronger for this machine-learning workload than Go's current ecosystem.

## Features in this first implementation

- Transcribe a supported audio recording into a Standard MIDI File.
- Keep the original Basic Pitch chromatic output when no scale is specified.
- Optionally constrain notes to Western scales or common Arabic maqam templates.
- Represent quarter-tone scale notes using MIDI pitch-wheel messages rather than rounding every note to the nearest semitone.
- Expose a command-line interface and a small Python API.

Supported scale profiles currently include:

| Family | Profiles |
| --- | --- |
| Arabic maqamat | Rast, Bayati, Hijaz, Nahawand, Kurd, Ajam, Saba, Sikah |
| Western scales | Major, Minor, Harmonic Minor, Melodic Minor |

These are initial octave pitch-collection templates. Real maqam practice is more nuanced: melodic direction, jins, modulation, regional tuning, and performance style can change the notes used. The templates are intended as an editable starting point, not as a claim that every maqam performance can be represented by one fixed scale.

## Installation

Use Python 3.10 or 3.11 in this initial release.

~~~bash
git clone https://github.com/asimawdah/midi-transformer.git
cd midi-transformer
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[transcription]"
~~~

On Windows, activate the environment with .venv\Scripts\activate.

## Usage

Basic transcription (no scale correction):

~~~bash
midi-transformer input.mp3 output.mid
~~~

Constrain the transcription to A Nahawand:

~~~bash
midi-transformer input.mp3 output.mid --maqam nahawand --tonic A
~~~

Constrain it to C Rast, including quarter-tone output:

~~~bash
midi-transformer input.wav output.mid --maqam rast --tonic C
~~~

Replace an existing output file by adding --force.

Available profiles can be listed with:

~~~bash
midi-transformer --help
~~~

## Python API

~~~python
from midi_transformer.transcriber import transcribe_audio

transcribe_audio("song.mp3", "song.mid")
transcribe_audio(
    "arabic-song.wav",
    "arabic-song.mid",
    scale_name="bayati",
    tonic="D",
)
~~~

## Current limitations

- This is a first working foundation, not yet a universal transcription system. A mixed commercial recording can contain vocals, several instruments, percussion, effects, and dense arrangements that are difficult to separate accurately.
- Basic Pitch is designed for pitched-note transcription. Dedicated drum/percussion recognition and rhythm-pattern reconstruction are still future work.
- Automatic maqam and tonic recognition is not included yet. Select a profile and tonic explicitly for now.
- The scale profiles are simplified. Advanced maqam-aware transcription will need melodic-context analysis, jins transitions, tuning estimation, and test recordings from multiple musical traditions.
- Scale-constrained export currently replaces the model's original expressive pitch-bend curves with fixed tuning offsets per note group; preserving bends and ornaments is a planned improvement.
- The quarter-tone exporter uses independent MIDI channels for different pitch-wheel offsets. Standard MIDI 1.0 has a finite number of channels, so extremely complex tuning combinations may exceed that limit.

## Development

~~~bash
python -m pip install -e ".[dev]"
python -m pytest
~~~

Contributions and real-world audio test cases are welcome.
