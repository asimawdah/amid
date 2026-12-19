# AMID processing pipeline

## Audio-to-MIDI

1. Validate the source and output path.
2. Run Basic Pitch for pitched-note transcription. This can preserve detected pitch bends, but the model is general-purpose and works best when one instrument dominates.
3. If requested, use Demucs source separation and transcribe the returned stems independently.
4. If requested, create a percussion track through DrumScript for conventional kits or the local DSP mapping for Arabic percussion.
5. By default, rank maqam candidates from MIDI note/pitch-bend data and analyze tempo, beat times and candidate iqa' cycles from the audio.
6. Write the original note transcription to MIDI in auto mode and write a JSON analysis sidecar. Explicit maqam correction is a separate, destructive path.

## Default audio analysis

The default analysis report contains:
- estimated tempo and beat-time positions;
- meter hypotheses;
- ranked iqa' candidates from an onset-pattern template comparison;
- maqam/tonic candidate from the MIDI note distribution;
- track, note and pitch-bend counts.

The iqa' estimate is an explainable DSP baseline, not a trained rhythm recognizer. Tempo doubling/halving, syncopation and multiple percussion layers can change the ranking. The score is a similarity measure, not a probability.

## Arabic model training pipeline

1. Extract a 36-bin-per-octave CQT and onset/timbre features from audio for which training rights have been verified.
2. A qualified annotator adds frame-level maqam/jins/ornament segments, time-local modulation events, lead pitch contour, and clip-level iqa' labels.
3. For percussion, add event types and times. Mark the recording percussion-complete only after checking silent intervals. For timing, mark beat/downbeat arrays and set the rhythm-complete flag only when the full clip is covered.
4. Store data paths, group identity, source citation, license, rights evidence, attribution and commercial-use permission in the manifest; AMID's validator rejects missing/unknown rights fields.
5. Split by group_id or recording_id into train, validation and untouched test groups. The test fraction defaults to 15% and is never used for checkpoint selection.
6. Build the model label vocabulary from training groups only; record and ignore unseen validation-only labels rather than leaking them into the output head.
7. Train the temporal multi-task model and select the checkpoint using validation loss.
8. Restore the best validation checkpoint and report one final group-disjoint test evaluation; do not tune against those scores.
9. Evaluate separately on traditions and instruments that were never present in training.

The network learns only from supplied annotations. It must not synthesize missing jins, modulation or ornament labels from a whole-recording maqam field.

## Data-source limits

- OCMR contains derived pitch features, not source audio.
- ORD-CC32 distributes metadata and pitch features but not original historical source audio.
- YMGD supplies regional genre labels, not note/maqam annotations.
- DiArMaqAr provides theory/reference structures, not timestamped performance annotations.
- The Arab-Andalusian corpus provides audio and scores but represents a distinct musical tradition and carries non-commercial terms.

## MIDI export

- Auto maqam mode leaves original detected notes and pitch bends untouched.
- Explicit scale correction constrains note events and can remove expressive tuning.
- Percussion stays separate from maqam scale correction.
- Microtonal writing uses MIDI Pitch Bend; independent pitch bends consume channels and MIDI 1.0 has a finite channel count.
