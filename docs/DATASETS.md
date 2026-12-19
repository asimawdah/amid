# Arabic music datasets and data licensing

AMID keeps audio, derived pitch features, musicological reference data and labels separate. They are not interchangeable: a pitch histogram is not audio, a regional genre label is not a note transcription, and a public API is not a license to reuse everything it exposes.

## Catalog

| Resource | Contents and useful labels | Limitations | License / use |
| --- | --- | --- | --- |
| [Yemeni Music Genres Dataset (YMGD)](https://doi.org/10.5281/zenodo.19543208) | 1,150 30-second WAV clips across Sana'ani, Hadhrami, Tihami, Lahji and Adeni traditions. | Five regional genre labels; no note, maqam, jins, ornament or iqa' timestamps. Use it for regional style/timbre adaptation, not maqam supervision. | The article is CC BY 4.0. Verify asset-level audio rights and original source notices before reuse or redistribution. |
| [Open Corpus for Arabic Maqam Recognition (OCMR)](https://lanfrica.com/en/record/open-corpus-for-arabic-maqam-recognition-ocmr) | 1,525 recordings represented by non-invertible pitch features; 33 maqam classes. | Original audio is not distributed. Labels are recording-level, not timed jins/modulation/ornament annotations. | CC BY-NC 4.0; non-commercial use only unless permission is obtained. |
| [ORD-CC32](https://doi.org/10.5281/zenodo.15682346) | Historical Cairo Congress metadata, selected pitch tracks, maqam/iqa'/form annotations and some tonic metadata. | Original recordings are not included in the research feature package. | CC BY-NC 4.0; original recordings have separate rights. |
| [Arab-Andalusian Music Corpus](https://doi.org/10.5281/zenodo.1291776) | 164 concert recordings (over 125 hours), audio, MusicXML scores and pitch descriptors; labels include mizan, nawba and tab. | Specific Maghrebi-Andalusian tradition, not a universal Arabic corpus. | CC BY-NC 4.0. |
| [DiArMaqAr](https://diarmaqar.net/en) | Structured tuning systems, maqamat, ajnas, suyur and modulation reference material, with bibliographic context. | Theory/reference knowledge, not timestamped performance audio labels. | API OpenAPI specification declares CC BY-NC-SA 4.0. Commercial use needs permission. |
| [MaqamNet](https://github.com/josephbakarji/maqamnet) | Research code and derived pitch features from Arabic oud taqasim, ORD-CC32 and Maqam-478. | Research baseline and derived features, not a general downloadable source-audio corpus. | Repository code is MIT; source data keep their original licenses. |
| [Maqam World](https://www.maqamworld.com/) | Educational iqa' and jins taxonomy, descriptions and remote examples. | No blanket license for copying third-party audio or notation. | Link to original pages; do not mirror media without permission. |

Run amid datasets to display this catalog in the terminal.

## Data strategy

1. Use Yemeni recordings for regional genre/timbre experiments only within the verified rights of each clip.
2. Use OCMR and ORD-CC32 as non-commercial feature/metadata benchmarks. They cannot train a raw-audio-to-MIDI model by themselves.
3. Use the Arab-Andalusian corpus for score-aligned research in its musical tradition, under its non-commercial terms.
4. Use DiArMaqAr as a provenance-aware theoretical vocabulary for maqam, jins and modulation. It does not turn an audio segment into a correctly labeled training example automatically.
5. For frame-wise jins changes, modulations and ornaments, obtain permission-cleared audio and timestamped labels reviewed by qualified musicians from the tradition.

## Feature and annotation manifest

AMID does not redistribute third-party recordings. Create features from audio you have rights to use:

~~~
amid features recording.wav --output data/features/recording.npy
~~~

The command writes a feature matrix and a JSON template. Fill the JSON with reviewed labels, then make a CSV manifest:

~~~
recording_id,group_id,feature_path,annotation_path
performance-a,session-a,features/performance-a.npy,annotations/performance-a.json
performance-b,session-b,features/performance-b.npy,annotations/performance-b.json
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
  "ornaments": [
    {"start": 4.2, "end": 4.8, "type": "trill"},
    {"start": 9.1, "end": 9.7, "type": "glissando"}
  ],
  "provenance": {
    "audio_source": "source and recording identifier",
    "rights_status": "permission confirmed",
    "annotator_ids": ["annotator-01"],
    "annotation_notes": "tuning system, region and uncertainty"
  }
}
~~~

Times are seconds. Add measured tonic/tuning in cents or frequency, instrument, regional tradition, performer/session, beat times, downbeats, modulation target and confidence when known. Keep unknown labels empty rather than inventing them. The group_id groups the same session/performer/source for leakage-aware train/validation splitting.

## Rights policy

- Do not commit audio, model weights, derived features or archives unless the specific license permits it.
- Do not combine non-commercial training material into a model marketed for unrestricted commercial use without advice and permission from the rights holders.
- Retain DOI, source URL, license version, access date, rights status, attribution, annotator and preprocessing version in the private corpus manifest.
- A publicly accessible streaming URL does not prove permission to download, redistribute or train on the recording.
