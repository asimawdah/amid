# AMID — Audio to MIDI and Arabic Music Intelligence

AMID converts audio into editable MIDI and writes a default analysis report covering tempo, beat times, likely iqa' cycles, note tracks and automatic maqam candidates. It also includes an optional training pipeline for a temporal Arabic music model covering maqam, jins, ornaments and iqa'.

The project is an extensible research/engineering system, not a claim of perfect transcription. Dense recordings, overlapping instruments, microtonal phrasing, regional rhythmic styles and expressive ornaments require dedicated data and evaluation. The Arabic neural architecture is provided, but pretrained weights are not bundled.

## Capabilities

- Polyphonic audio-to-MIDI note transcription using Spotify Basic Pitch.
- Optional Demucs source separation into stems before transcription.
- Default tempo/beat/iqa' analysis and JSON sidecar report.
- Automatic maqam/key candidate analysis on detected MIDI notes, preserving the original notes in auto mode.
- Quarter-tone aware pitch representation and MIDI pitch-bend export.
- Optional Western drum transcription through DrumScript or the built-in DSP baseline.
- Approximate Arabic percussion event mapping for dum, tak, slap, riq and shaker.
- CQT feature extraction at 36 bins per octave for microtonal model research.
- An optional temporal multi-task neural architecture for frame-wise maqam, jins, explicit maqam/jins transitions, ornaments, microtonal lead-pitch contour, percussion strokes, beat/downbeat timing and clip-level iqa'.
- Dataset catalog with known contents, limitations and license/use restrictions.

## Installation

Python 3.10 and 3.11 are supported by this package version.

~~~bash
git clone https://github.com/asimawdah/midi-transformer.git
cd midi-transformer
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[full]"
~~~

Install the optional PyTorch model-training dependency separately:

~~~bash
python -m pip install -e ".[arabic-ml]"
~~~

Development and tests:

~~~bash
python -m pip install -e ".[dev]"
python -m pytest
~~~

## Quick start: conversion and automatic analysis

~~~bash
amid song.mp3 song.mid
~~~

This shorthand runs the convert command with automatic maqam analysis and rhythm analysis enabled. It creates:

- song.mid — editable MIDI transcription;
- song.analysis.json — tempo, beat times, meter/iqa' candidates, maqam candidate and MIDI track summary.

Use the analysis subcommand without converting to MIDI:

~~~bash
amid analyze-audio song.mp3 --output song.analysis.json
amid analyze song.mid --top 8
~~~

The rhythm report is a ranked DSP hypothesis using beat tracking and onset patterns. Its scores are similarities, not calibrated probabilities. It cannot guarantee correct iqa' recognition for every recording.

Disable the default JSON audio analysis:

~~~bash
amid song.mp3 song.mid --no-auto-analysis
~~~

Basic Pitch handles note transcription. It works best when one instrument dominates; use separation to reduce overlapping sources:

~~~bash
amid convert song.mp3 song-separated.mid --separate
amid convert song.mp3 song-full.mid --separate --drums
~~~

Arabic percussion mapping:

~~~bash
amid convert arabic-song.mp3 arabic-song.mid --separate --drums --drum-style arabic
~~~

The Arabic drum classifier remains a DSP approximation, not a trained darbuka/riq performance model. Drum tracks are opt-in because adding uncertain hits to every conversion can make the MIDI less useful.

## Maqam and quarter tones

Auto mode estimates a likely maqam and keeps Basic Pitch notes and pitch bends unchanged:

~~~bash
amid song.mp3 song.mid
amid analyze song.mid --top 8
~~~

To constrain pitches to an explicit maqam:

~~~bash
amid song.mp3 song-bayati.mid --maqam bayati --tonic D
amid song.mp3 song-sikah.mid --maqam sikah --tonic E-half-flat
~~~

Explicit scale constraint is destructive: it moves detected notes to a fixed pitch collection and may remove expressive intonation. Keep an unconstrained export as a reference. Current built-in profiles include Rast, Bayati, Hijaz, Nahawand, Kurd, Ajam, Saba, Sikah, Huzam, Jiharkah, Nikriz, Nawa Athar, Lami and common Western scales.

These profiles are pitch-collection approximations. Real maqam performance depends on jins, register, melodic direction, phrase endings, modulation, regional tuning and ornamentation.

## Arabic model: extract, annotate, train

The included temporal neural model has separate heads for:
- frame-wise maqam and jins;
- explicit, timestamped maqam/jins transition classes;
- frame-wise ornaments;
- continuous lead-melody pitch contour in MIDI cents;
- frame-wise percussion stroke labels;
- beat and downbeat timing;
- clip-level iqa'. The current training checkpoint is v5; labels are built from training performers/sessions only, and validation-only labels are reported without leaking into the model.

Extract features from an audio file for which you have training rights:

~~~bash
amid features recordings/song.wav --output data/features/song.npy
~~~

This writes the microtonal CQT feature array and a JSON annotation template. Have qualified musicians complete the labels. Then create a CSV manifest:

~~~csv
recording_id,group_id,feature_path,annotation_path,source_url,source_doi,license,rights_status,rights_evidence,commercial_use,attribution
song-a,session-a,features/song-a.npy,annotations/song-a.json,https://archive.example/song-a,,CC BY 4.0,verified_open_license,https://archive.example/license,allowed,Artist and archive credit
song-b,session-b,features/song-b.npy,annotations/song-b.json,https://archive.example/song-b,,CC BY-NC 4.0,verified_open_license,https://archive.example/license,not_allowed,Artist and archive credit
~~~

Run the rights and data-integrity checks first:

~~~bash
amid validate-corpus --manifest data/manifest.csv
# Require every source to allow commercial model training:
amid validate-corpus --manifest data/manifest.csv --commercial-use
~~~

Train only after the annotation labels and rights evidence have been reviewed:

~~~bash
amid train --manifest data/manifest.csv --output models/arabic-sequence.pt --epochs 40 --validation-fraction 0.2 --test-fraction 0.15
# Add --commercial-use only when every source explicitly permits it.
amid song.wav song.mid --arabic-model models/arabic-sequence.pt
amid theory export --output data/reference/diarmaqar.json
# Fetch a bounded set of tuning/start-note realizations (default: 8):
amid theory export --include-realizations --max-contexts 8
# Fetch every context (many API requests):
amid theory export --include-realizations --all-contexts
~~~

The group_id keeps excerpts from one performer/session/source together during the separate train, validation and untouched test splits. Validation selects the checkpoint; the final test metrics are calculated once using performer/session groups that were not used in training or checkpoint selection. The default split is 65% train, 20% validation and 15% test by unique group (rounded to complete groups). Include `rhythm_annotations_complete`, `beat_times`, `downbeat_times`, `percussion_annotations_complete` and `percussion_events` only after specialist review. Incomplete percussion labels are never converted into silence labels. A model checkpoint is trained only when this command completes using actual annotated data. Pass the trained checkpoint with --arabic-model during conversion or --model to analyze-audio. No trained weights are bundled with the package. Check the checkpoint's provenance and reuse scope before distributing or deploying it.

See docs/ARABIC_MODEL.md for architecture, annotation schema and evaluation criteria. See docs/DATASETS.md for data resources and licenses. Use `amid theory export` to sync bilingual maqam/jins/tuning/reference metadata from DiArMaqAr. This export is theoretical reference data, not audio training data. Check the archive's current terms before redistribution or any commercial use; AMID does not assume a license not declared by the source.

## Arabic audio and reference resources

AMID documents these sources rather than mirroring copyrighted music:
- Yemeni Music Genres Dataset: regional genre examples, not note-level labels.
- OCMR: 1,525 derived pitch-feature records with 33 maqam classes; no source audio.
- ORD-CC32: historical maqam/iqa' metadata and derived pitch features.
- Arab-Andalusian Music Corpus: audio and MusicXML scores in a specific Maghrebi-Andalusian tradition.
- DiArMaqAr: structured maqam, jins, tuning and modulation references.
- Maqam-478: 478 Quranic vocal-recitation samples across eight maqams, accessible under an author licensing agreement.
- Maqamat.dev: linked Quranic recitation recordings with per-asset licenses.
- OTMM: 1,000 Ottoman-Turkish makam examples, but the audio itself is not redistributed; use only as a separate transfer-learning reference.
- MaqamNet: published research baseline and reproducible code.

Important: OCMR, ORD-CC32 and the Arab-Andalusian collection have non-commercial restrictions reported by their dataset records. The DiArMaqAr API documentation describes endpoints and attribution but does not clearly state a blanket data reuse license; verify current archive terms. YMGD's article is CC BY 4.0, but the rights to each underlying recording still need checking. Public URLs are not automatic training permission. Run amid datasets for the current catalog and read docs/DATASETS.md before using any data.

## Commands

~~~bash
amid song.mp3 song.mid
amid convert song.mp3 song.mid --maqam auto
amid analyze-audio song.mp3 --output analysis.json
amid analyze song.mid --top 8
amid features song.wav --output features/song.npy
amid train --manifest manifest.csv --output model.pt
amid datasets
amid theory export --output data/reference/diarmaqar.json
amid maqamat
amid separate song.mp3 --output-dir stems
amid --help
amid --version
~~~

## Current limitations

- Basic Pitch is a general-purpose transcription model, not an Arabic-instrument model. Demucs separation helps but cannot perfectly isolate instruments.
- The automatic iqa' analysis is a tempo/onset-template baseline; similar cycles and syncopation can confuse it.
- Arabic drum labels are approximate and not learned from a specialist percussion corpus.
- The temporal Arabic network is an architecture and training pipeline, not a pretrained or validated universal model. Its v5 heads support percussion strokes and beat/downbeat positions only when specialist annotations are complete and supplied. It now refuses to train from manifests that omit explicit source/license/right fields.
- Existing open Arabic maqam corpora largely provide recording-level labels or derived pitch features. Timestamped jins, modulation, ornaments and microtonal performance ground truth still require a curated expert-annotated corpus.
- Data access and reuse rights differ by dataset and source recording. Non-commercial source data must not silently be turned into an unrestricted commercial model.

## Research and technical references

- [Spotify Basic Pitch](https://github.com/spotify/basic-pitch)
- [Demucs](https://github.com/facebookresearch/demucs)
- [DrumScript](https://drumscript.github.io/DrumScript/latest/)
- [MaqamNet](https://github.com/josephbakarji/maqamnet)
- [DiArMaqAr](https://diarmaqar.net/en)
- [Maqam World](https://www.maqamworld.com/)
