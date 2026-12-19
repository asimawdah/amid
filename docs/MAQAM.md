# Arabic maqam and quarter-tone handling

AMID represents pitch intervals in quarter-tone steps: 24 steps per octave. A step therefore represents half of an equal-tempered semitone. MIDI note numbers remain semitone-based; MIDI Pitch Bend carries the fractional offset.

## Current templates

The values in this table are relative to the selected tonic and shown in semitones. Quarter-tone values appear as .5.

| Profile | Relative intervals |
| --- | --- |
| Rast | 0, 2, 3.5, 5, 7, 9, 10.5 |
| Bayati | 0, 1.5, 3, 5, 7, 8, 10 |
| Hijaz | 0, 1.5, 4, 5, 7, 8, 10 |
| Nahawand | 0, 2, 3, 5, 7, 8, 10 |
| Kurd | 0, 1, 3, 5, 7, 8, 10 |
| Ajam | 0, 2, 4, 5, 7, 9, 11 |
| Saba | 0, 1.5, 3, 4, 7, 8, 10 |
| Sikah | 0, 1.5, 3, 5, 7, 8.5, 10 |
| Huzam | 0, 1.5, 3, 5, 7, 8.5, 10 |
| Jiharkah | 0, 2, 4, 5, 7, 9, 10 |
| Nikriz | 0, 2, 4, 6, 7, 8, 10 |
| Nawa Athar | 0, 2, 3, 5, 6, 8, 10 |
| Lami | 0, 2, 3.5, 5, 7, 8.5, 10 |

These profiles are simplified octave pitch collections. They should not be treated as exhaustive or authoritative definitions of all regional traditions.

## Quarter-tone tonics

Common equal-tempered note names are supported alongside quarter-tone names such as:

- E-half-flat
- B-half-flat
- C-half-sharp
- D-half-sharp

Example:

~~~bash
amid song.mp3 song-sikah.mid --maqam sikah --tonic E-half-flat
~~~

## How automatic analysis works

The current analyzer:
1. Reads pitched MIDI notes and their durations and velocities.
2. Estimates the pitch class using the note number and available pitch-bend messages.
3. Compares the weighted 24-bin pitch-class distribution with each supported template and tonic.
4. Returns the highest-scoring candidates.

The score is a template-fit measure, not a calibrated probability. Relative modes can share the same pitch collection, and a short extract may not contain enough evidence to infer a maqam reliably.

## What a stronger Arabic music model still needs

A production-quality system needs more than a static note set. The next research and engineering steps include:
- Detecting the jins (tetrachord/pentachord) and its register.
- Modeling ascending and descending forms separately.
- Tracking modulation between ajnas and maqamat.
- Detecting phrase-final and resting tones.
- Estimating instrument-specific tuning and continuous pitch bends.
- Training and evaluating against permission-cleared, labeled recordings across regional traditions and performance styles.
