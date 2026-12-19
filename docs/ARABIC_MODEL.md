# AMID Arabic temporal model

## What is implemented

AMID now contains a trainable temporal multi-task neural architecture and a reproducible training pipeline. The model predicts:
- frame-wise maqam;
- frame-wise jins;
- frame-wise maqam/jins transition classes (for example Bayati → Rast);
- frame-wise ornament classes;
- frame-wise continuous lead-melody pitch in absolute MIDI cents;
- recording-level iqa' class;
- frame-wise percussion-stroke classes (for example dum, tak, slap, riq);
- frame-wise beat and downbeat timing.

The encoder is a temporal residual convolution network. Input features are a 36-bin-per-octave CQT over five octaves (180 tonal bins, approximately 20-cent spacing) plus onset strength, RMS energy and spectral centroid, for 183 float features per frame. It uses per-frame channel LayerNorm rather than batch statistics, so padded frames do not shift normalization statistics.

The current checkpoint format is v5. The training split is created by performer/session group before the output vocabulary is built; classes found only in validation are reported as unseen and are not added to the model. The repository contains model architecture, training and inference code, **not pretrained weights**. Installing AMID does not train it. A checkpoint exists only after running training on a real, permission-cleared, human-annotated corpus. Once trained, pass the checkpoint with --arabic-model during conversion or --model to analyze-audio. A song-level maqam label cannot teach where a modulation occurs, and an iqa' label cannot teach percussive stroke timing.

## Install and train

~~~
python -m pip install -e ".[analysis,arabic-ml,dev]"
amid features audio/song.wav --output data/features/song.npy
amid datasets
amid validate-corpus --manifest data/manifest.csv
amid train --manifest data/manifest.csv --output models/arabic-sequence.pt --epochs 40 --validation-fraction 0.2 --test-fraction 0.15
# Require every source to allow commercial model training:
amid train --manifest data/manifest.csv --output models/arabic-commercial.pt --commercial-use
~~~

Feature matrix shape is [frames, 183]. Sample rate and hop length are stored in the annotation template.

## Annotation protocol

- **Maqam:** annotate the actual active maqam through time, not merely the song title or first phrase.
- **Jins:** mark the active jins with start/end timestamps. Where possible, record register, melodic role and the tradition-specific name.
- **Modulation:** annotate a time interval with `from_maqam` and `to_maqam`, or `from_jins` and `to_jins`. Example: `{"start": 10.4, "end": 12.0, "from_maqam": "Bayati", "to_maqam": "Rast"}`. A modulation is a transition sequence, not simply a change in pitch histogram.
- **Ornament:** time-local labels such as trill, vibrato, glissando, grace note, mordent, melisma or portamento. Agree on a written taxonomy first.
- **Iqa':** record the cycle class and, where possible, beat/subdivision grid, downbeat, meter and tempo. Set `rhythm_annotations_complete: true` only when the beat and downbeat lists cover the complete recording; provide both arrays, even though they may not include every subdivision.
- **Percussion strokes:** annotate each detected event in `percussion_events` with a reviewed `type` (dum, tak, slap, riq, shaker, etc.) and onset time. Set `percussion_annotations_complete: true` only when the entire recording, including silent percussion intervals, has been checked. Partial percussion labels remain positive-only observations; unlabelled time is never treated as silence.
- **Quarter-tone intonation:** add a monophonic lead contour as timestamped absolute MIDI cents (MIDI note number multiplied by 100, plus the measured cent offset). At least two points are required; only the interval between supplied points is supervised. Do not assume all half-flats are exactly 50 cents or that every region uses the same tuning system.
- **Provenance:** recording ID, performer/session, tradition, rights status, source and annotator IDs.

Example annotation:

~~~
{
  "sample_rate": 22050,
  "hop_length": 512,
  "maqam": "Bayati",
  "iqa": "Maqsum",
  "segments": [
    {"start": 0.0, "end": 10.4, "maqam": "Bayati", "jins": "Bayati"},
    {"start": 10.4, "end": 18.0, "maqam": "Rast", "jins": "Rast"}
  ],
  "ornaments": [{"start": 2.1, "end": 2.6, "type": "trill"}],
  "modulations": [
    {"start": 10.4, "end": 12.0, "from_maqam": "Bayati", "to_maqam": "Rast"}
  ],
  "pitch_contour": [
    {"time": 0.0, "midi_cents": 6000.0},
    {"time": 0.5, "midi_cents": 6050.0},
    {"time": 1.0, "midi_cents": 6100.0}
  ],
  "rhythm_annotations_complete": true,
  "beat_times": [0.0, 0.5, 1.0, 1.5],
  "downbeat_times": [0.0, 1.0],
  "percussion_annotations_complete": true,
  "percussion_events": [
    {"time": 0.0, "type": "dum", "duration": 0.08},
    {"time": 0.5, "type": "tak", "duration": 0.06},
    {"time": 1.0, "type": "slap", "duration": 0.07}
  ]
}
~~~

The CSV manifest requires recording_id, group_id, feature_path, annotation_path, source_url or source_doi, license, rights_status, rights_evidence, commercial_use and attribution. The accepted rights_status values are `verified_open_license`, `permission_granted`, `public_domain` and `research_only`; commercial_use must be `allowed` or `not_allowed`. Add source citations and evidence locations for every row. AMID creates three mutually exclusive group-level partitions: training (default 65%), validation (20%) and final test (15%). Validation selects the best checkpoint; the test groups are not used for gradient updates, vocabulary construction or checkpoint selection. The label vocabulary is built from training groups only. Validation/test-only labels are recorded in checkpoint metadata and ignored for score calculations rather than leaking into untrained output classes. The final test loss and metrics are stored in the checkpoint after restoring the best validation weights. The validator does not independently verify the authenticity or legal sufficiency of a license or permission document.

## Evaluation before a production claim

Do not describe an untrained architecture or a training loss as a professional Arabic model. Before calling a checkpoint production-ready, report:
- macro-F1, per-class precision/recall and confusion matrices for maqam, jins, modulation, ornament, percussion and iqa';
- beat/downbeat precision, recall and F1 at the declared frame tolerance;
- modulation-boundary F1 at a declared timestamp tolerance;
- onset/offset error and pitch deviation in cents for transcription; report lead-contour MAE separately;
- performer/session-disjoint and tradition-disjoint held-out test results; AMID now retains a group-disjoint final test split, but a second tradition-disjoint corpus evaluation remains a separate release gate;
- performance by voice/instrument, region, recording quality and polyphony;
- confidence calibration, abstention for unknown labels and inter-annotator agreement.

The OCMR paper reports 66.20% accuracy for its adapted tomato baseline on its 33-maqam dataset. That result belongs to that experiment, not AMID. OCMR supplies derived pitch features rather than source audio and does not provide timestamped jins, modulation and ornament ground truth, so it cannot alone train all heads introduced here.

## Default rhythm detection

Every standard conversion now attempts to write a JSON report alongside the MIDI. It includes tempo, beat times, meter hypotheses and ranked iqa' templates. The baseline uses onset-envelope correlation and is intentionally transparent. Similar cycles, syncopation, tempo doubling/halving, accompaniment bleed and regional variation can make the true iqa' ambiguous. Similarity scores are not probabilities, and the report is not a substitute for expert labels.
