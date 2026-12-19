# AMID transcription pipeline

## Processing modes

### Direct conversion

The original audio is passed to Basic Pitch. This is the lightest path and is most suitable when one pitched instrument dominates the recording.

### Separated conversion

When the separation option is enabled, AMID invokes Demucs and looks for these stems:
- vocals
- bass
- drums
- other
- guitar and piano when supplied by a six-source model

Each pitched stem is transcribed independently with Basic Pitch, then combined into a multi-instrument MIDI file. The source names are kept as track labels. Stem separation is not perfect and may leave bleed or artifacts.

### Percussion

Western kit transcription can use DrumScript when installed. DrumScript currently labels its release as alpha; results should be reviewed and corrected.

For Arabic percussion, AMID uses a small DSP baseline that detects onsets, measures low/mid/high spectral energy, and maps event classes to available General MIDI percussion sounds. This is a starting point for darbuka/riq-like patterns, not a learned model of Arabic rhythmic cycles.

## MIDI export

- Unconstrained conversion keeps the Basic Pitch MIDI, including its detected pitch bends.
- Automatic maqam analysis ranks templates but does not retune the MIDI.
- Explicit scale-constrained export snaps note events to the selected template and writes quarter-tone offsets with MIDI Pitch Bend.
- Percussion stays on MIDI channel 10 (zero-based channel 9) and is not scale-snapped.

## Known engineering constraints

- Standard MIDI 1.0 has 16 channels. Channel 10 is reserved for percussion in General MIDI. Many independently tuned melodic tracks can therefore exceed the available channels.
- The explicit maqam correction path currently uses a fixed pitch-wheel offset per pitch group. It does not yet preserve each note's original time-varying pitch-bend curve.
- The analyzer uses pitch-class fit. It does not yet model melodic transitions, jins changes, or modulation.
- A single source stem can still contain multiple instruments; the six-source Demucs model is not a complete instrument separator.

## Validation strategy

The tests cover scale mapping, quarter-tone tonic spellings, MIDI pitch-bend messages, percussion channel preservation, scale ranking, and separation command handling. Model-quality evaluation still requires a test corpus of real recordings with human-annotated notes, instrument labels, drum events, and maqam metadata.
