# Arabic music datasets and data licensing

AMID keeps audio, derived pitch features, musicological reference data and labels separate. They are not interchangeable: a pitch histogram is not audio, a regional genre label is not a note transcription, and a public API is not a license to reuse everything it exposes.

## Catalog

| Resource | Contents and useful labels | Limitations | License / use |
| --- | --- | --- | --- |
| [Yemeni Music Genres Dataset (YMGD)](https://doi.org/10.5281/zenodo.19543208) | 1,150 30-second WAV clips across Sana'ani, Hadhrami, Tihami, Lahji and Adeni traditions. | Five regional genre labels; no note, maqam, jins, ornament or iqa' timestamps. A Mendeley record (DOI [10.17632/4dz97g6kyx.1](https://doi.org/10.17632/4dz97g6kyx.1)) appears to describe the same five-style collection; treat it as an alternate record/version, not a second dataset. | The article is CC BY 4.0. Verify each audio asset's rights and original source notices before reuse or redistribution. |
| [Open Corpus for Arabic Maqam Recognition (OCMR)](https://lanfrica.com/en/record/open-corpus-for-arabic-maqam-recognition-ocmr) | 1,525 recordings represented by non-invertible pitch features; 33 maqam classes. | Original audio is not distributed. Labels are recording-level, not timed jins/modulation/ornament annotations. | CC BY-NC 4.0; non-commercial use only unless permission is obtained. |
| [ORD-CC32](https://doi.org/10.5281/zenodo.15682346) | Historical Cairo Congress metadata, selected pitch tracks, maqam/iqa'/form annotations and some tonic metadata. | Original recordings are not included in the research feature package. | CC BY-NC 4.0; original recordings have separate rights. |
| [Arab-Andalusian Music Corpus](https://doi.org/10.5281/zenodo.1291776) | 164 concert recordings (over 125 hours), audio, MusicXML scores and pitch descriptors; labels include mizan, nawba and tab. | Specific Maghrebi-Andalusian tradition, not a universal Arabic corpus. | CC BY-NC 4.0. |
| [DiArMaqAr](https://diarmaqar.net/en) | Structured tuning systems, maqamat, ajnas, suyur and modulation reference material, with bibliographic context. | Theory/reference knowledge, not timestamped performance audio labels. | Verify the archive's current reuse terms; the API reference does not itself establish a blanket data license. |
| [Maqam-478](https://doi.org/10.1109/ACCESS.2021.3098415) | 478 Quranic recitation files across eight maqam labels, from two reciters, described in the 2021 paper. The authors state access is by request under a licensing agreement. | Vocal Quranic recitation, not instrumental songs; no iqa', jins or timestamped modulation labels. MaqamNet includes 421 derived pYIN pitch caches, not the original audio. | No blanket public license is assumed; request source audio from the authors and confirm permitted uses. |
| [Maqamat.dev](https://maqamat.dev/) | An index of Quranic-recitation audio excerpts with links to the individual source recordings. | Vocal recitation domain; labels do not provide a general Arabic music/iqa' training set. | The site reports CC0 1.0 on short excerpts and CC BY-SA 4.0 on full-surah recordings; verify the license on every source asset. |
| [OTMM Makam Recognition Dataset](https://github.com/MTG/otmm_makam_recognition_dataset) | 1,000 Ottoman-Turkish recordings (50 in each of 20 makams), with annotations and predominant-melody pitch tracks. | Due to copyright, original audio is not distributed; Ottoman-Turkish makam labels must not be merged with Arabic maqam labels without expert mapping. | CC BY-NC-SA 4.0; suitable only for non-commercial cross-tradition research under its license. |
| [MaqamNet](https://github.com/josephbakarji/maqamnet) | Research code and derived pitch features from Arabic oud taqasim, ORD-CC32 and Maqam-478. | Research baseline and derived features, not a general downloadable source-audio corpus. | Repository code is MIT; source data keep their original licenses. |
| [AMICOR](https://github.com/FadiGhawanmeh/AMICOR) | About 7,000 parallel symbolic musical sentences across eight maqam-based sub-datasets; text and MATLAB representations preserve scale-degree sequences and durations. | Symbolic data, not a raw audio collection or note-aligned polyphonic recordings. Example audio is separate. | The repository README contains no LICENSE file; ask the authors for reuse permission before redistribution or training. |
| [AMICOR](https://github.com/FadiGhawanmeh/AMICOR) | About 7,000 parallel symbolic musical sentences across eight maqam-based sub-datasets; text and MATLAB representations preserve scale-degree sequences and durations. | Symbolic data, not a raw-audio collection or note-aligned polyphonic recordings; audio/video examples are separate. | The repository has no LICENSE file; obtain author permission before redistribution or training. |
| [Maqam World](https://www.maqamworld.com/) | Educational iqa' and jins taxonomy, descriptions and remote examples. | No blanket license for copying third-party audio or notation. | Link to original pages; do not mirror media without permission. |

Run amid datasets to display this catalog in the terminal. Run amid theory export to download the bilingual DiArMaqAr reference metadata (maqamat, ajnas, tuning systems, note names and sources) into a local JSON file. Use --include-realizations --max-contexts 8 for an initial sample of tuning/start-note realizations, or --all-contexts to request every context. The export is not a recording corpus; check source terms before reusing it.

## Data strategy

1. Use Yemeni recordings for regional genre/timbre experiments only within the verified rights of each clip.
2. Use OCMR and ORD-CC32 as non-commercial feature/metadata benchmarks. They cannot train a raw-audio-to-MIDI model by themselves.
3. Use the Arab-Andalusian corpus for score-aligned research in its musical tradition, under its non-commercial terms.
4. Use DiArMaqAr as a provenance-aware theoretical vocabulary for maqam, jins and modulation. It does not turn an audio segment into a correctly labeled training example automatically.
5. Maqam-478 and Maqamat.dev can add vocal-recitation examples when the individual audio rights permit it; keep this domain separate from instrumental song labels.
6. OTMM can support cross-tradition pitch/makam research, but its source audio is withheld and its Turkish modal labels are not Arabic ground truth.
7. AMICOR may support separate symbolic sequence and duration modelling, but its repository does not declare a reuse license; obtain author permission first. It does not train raw-audio transcription.
8. For frame-wise jins changes, modulations, ornaments and pitch contours, obtain permission-cleared audio and timestamped labels reviewed by qualified musicians from the tradition.

## Feature and annotation manifest

AMID does not redistribute third-party recordings. Create features from audio you have rights to use:

~~~
amid features recording.wav --output data/features/recording.npy
~~~

The command writes a feature matrix and a JSON template. Fill the annotation and rights fields with reviewed information, then make a CSV manifest. The required manifest columns are shown below. Valid rights_status values are `verified_open_license`, `permission_granted`, `public_domain` and `research_only`; commercial_use is `allowed` or `not_allowed`. Run `amid validate-corpus --manifest manifest.csv` before training. Add `--commercial-use` to validation and training only when every source allows that use.

~~~
recording_id,group_id,feature_path,annotation_path,source_url,source_doi,license,rights_status,rights_evidence,commercial_use,attribution
performance-a,session-a,features/performance-a.npy,annotations/performance-a.json,https://example.org/recording-a,,CC BY 4.0,verified_open_license,https://example.org/license,allowed,Artist and archive credit
performance-b,session-b,features/performance-b.npy,annotations/performance-b.json,https://example.org/recording-b,,CC BY-NC 4.0,verified_open_license,https://example.org/license,not_allowed,Artist and archive credit
~~~

Example annotation:

~~~
{
  "sample_rate": 22050,
  "hop_length": 512,
  "maqam": "Bayati",
  "iqa": "Maqsum",
  "segments": [
    {"start": 0.0, "end": 12.5, "maqam": "Bayati", "jins": "Bayati"},
    {"start": 12.5, "end": 18.0, "maqam": "Rast", "jins": "Rast"}
  ],
  "modulations": [
    {"start": 12.0, "end": 13.0, "from_maqam": "Bayati", "to_maqam": "Rast"}
  ],
  "ornaments": [
    {"start": 4.2, "end": 4.8, "type": "trill"},
    {"start": 9.1, "end": 9.7, "type": "glissando"}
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
    {"time": 0.5, "type": "tak", "duration": 0.06}
  ],
  "provenance": {
    "audio_source": "source and recording identifier",
    "rights_status": "permission confirmed",
    "annotator_ids": ["annotator-01"],
    "annotation_notes": "tuning system, region and uncertainty"
  }
}
~~~

Beat/downbeat arrays are seconds. Set `rhythm_annotations_complete` only when both timing arrays cover the whole recording. Set `percussion_annotations_complete` only after checking all silent gaps; partial percussion events are treated as positive-only evidence, never as proof of silence. Times are seconds. The manifest's group_id is required and keeps excerpts from the same performer/session/source together. AMID checks required rights fields and duplicate recording/asset paths, but it cannot independently verify legal ownership or whether a license permits model training. Add measured tonic/tuning in cents or frequency, instrument, regional tradition, performer/session, beat times, downbeats, modulation target and confidence when known. Keep unknown labels empty rather than inventing them. The group_id groups the same session/performer/source for leakage-aware train/validation splitting.

## Rights policy

- Do not commit audio, model weights, derived features or archives unless the specific license permits it.
- Do not combine non-commercial training material into a model marketed for unrestricted commercial use without advice and permission from the rights holders.
- Retain DOI, source URL, license version, access date, rights status, attribution, annotator and preprocessing version in the private corpus manifest.
- A publicly accessible streaming URL does not prove permission to download, redistribute or train on the recording.
