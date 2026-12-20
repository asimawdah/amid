"""Source-attributed catalog of Arabic music datasets and references."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetResource:
    name: str
    category: str
    contents: str
    labels: str
    license: str
    commercial_use: str
    url: str
    citation: str
    limitations: str


DATASETS = (
    DatasetResource(
        name="Yemeni Music Genres Dataset (YMGD)",
        category="audio",
        contents="1,150 WAV excerpts of 30 seconds each, sampled at 48 kHz, across five Yemeni regional styles.",
        labels="Sana'ani, Hadhrami, Tihami, Lahji and Adeni genre labels; not note-, maqam-, jins- or iqa'-level annotations.",
        license="The open-access article is CC BY 4.0; verify the Zenodo record and individual audio terms.",
        commercial_use="Do not assume all source recordings are commercially reusable; inspect asset-level rights and notices.",
        url="https://doi.org/10.5281/zenodo.19543208",
        citation="Al-Mekhlafi et al. (2026), Data in Brief 66, 112859.",
        limitations="Useful for regional genre and timbre adaptation, not exact-note or maqam supervision. A Mendeley record with DOI 10.17632/4dz97g6kyx.1 appears to document the same five-style Yemeni collection; treat it as an alternate record/version, not a second independent dataset.",
    ),
    DatasetResource(
        name="Open Corpus for Arabic Maqam Recognition (OCMR)",
        category="derived-pitch-features",
        contents="1,525 recordings represented by non-invertible pitch features; original audio is not distributed.",
        labels="33 maqam labels at recording level.",
        license="CC BY-NC 4.0.",
        commercial_use="Non-commercial use only unless separate permission is obtained.",
        url="https://lanfrica.com/en/record/open-corpus-for-arabic-maqam-recognition-ocmr",
        citation="Traver, Sidiq, Rowe and Eisenberg (ISMIR 2026), An Open Corpus for Arabic Maqam Recognition.",
        limitations="Not suitable for end-to-end audio transcription; does not provide frame-level jins, modulation or ornament labels.",
    ),
    DatasetResource(
        name="Open Research Dataset of the 1932 Cairo Congress (ORD-CC32)",
        category="derived-pitch-features-and-metadata",
        contents="Historical Congress metadata, selected pitch tracks and musical annotations.",
        labels="Maqam, iqa', musical form and selected tonic metadata.",
        license="CC BY-NC 4.0.",
        commercial_use="Non-commercial use only unless separate rights are obtained; original recordings are not included.",
        url="https://doi.org/10.5281/zenodo.15682346",
        citation="Bozkurt (2025), Zenodo, DOI 10.5281/zenodo.15682346.",
        limitations="Valuable research features and metadata, not downloadable source audio for training transcription.",
    ),
    DatasetResource(
        name="Arab-Andalusian Music Corpus",
        category="audio-and-scores",
        contents="164 concert recordings with more than 125 hours of audio, MusicXML scores and pitch descriptors.",
        labels="Musical form, mizan, nawba, tab and manually transcribed scores.",
        license="CC BY-NC 4.0.",
        commercial_use="Non-commercial use only unless permission is separately negotiated.",
        url="https://doi.org/10.5281/zenodo.1291776",
        citation="Chaachoo et al. (2018), Zenodo, DOI 10.5281/zenodo.1291776.",
        limitations="An important Maghrebi-Andalusian resource, but it does not represent all Arabic music traditions.",
    ),
    DatasetResource(
        name="Digital Arabic Maqam Archive (DiArMaqAr)",
        category="musicological-reference-data",
        contents="Structured tuning systems, maqamat, ajnas, suyur and modulation references with bibliographic sources.",
        labels="Theory and reference metadata; not timestamped performance audio annotations.",
        license="The API documentation does not state a blanket reuse license; verify current archive terms.",
        commercial_use="Do not assume commercial reuse is allowed; obtain permission or confirm the published data terms."
        url="https://diarmaqar.net/en",
        citation="Allami and El Khansa, Digital Arabic Maqam Archive (2024–2026).",
        limitations="An authoritative reference layer for vocabulary and priors, not an audio training corpus.",
    ),
    DatasetResource(
        name="MaqamNet research repository",
        category="code-and-derived-features",
        contents="Research code and derived-pitch features combined from Arabic Oud Taqasim, ORD-CC32 and Maqam-478.",
        labels="Recording-level maqam identification.",
        license="Repository code is MIT; data retain their respective source licenses.",
        commercial_use="The MIT code license does not grant commercial rights to its datasets.",
        url="https://github.com/josephbakarji/maqamnet",
        citation="Bakarji et al. (ISMIR 2026), Musicologically Interpretable Deep Learning Framework for Arabic Maqam Identification and Analysis.",
        limitations="Useful published baseline and reproducibility reference; its derived features are not raw audio.",
    ),
    DatasetResource(
        name="Maqam-478 Quranic recitation collection",
        category="permissioned-vocal-audio",
        contents="478 Quranic recitation excerpts associated with eight maqam classes; related research repositories publish pitch-derived caches for a subset.",
        labels="Recording-level maqam labels; source paper describes access by request under a licensing agreement.",
        license="No blanket public license is assumed; access is subject to the authors' agreement.",
        commercial_use="Do not download, redistribute or train commercially without explicit written permission.",
        url="https://doi.org/10.1109/ACCESS.2021.3098415",
        citation="Shahriar et al., Classifying Maqams of Qur’anic Recitations Using Deep Learning (IEEE Access, 2021).",
        limitations="Quranic recitation is a vocal domain, not instrumental song or iqa' ground truth. Request original audio from the authors.",
    ),
    DatasetResource(
        name="Maqamat.dev open Quranic recitations",
        category="vocal-recitation-audio",
        contents="An index of Quranic recitation recordings and excerpts hosted through Wikimedia Commons, with source-level attribution.",
        labels="Recitation audio, not consistently annotated with maqam, jins, modulation, ornaments or iqa'.",
        license="The index reports CC0 1.0 for short excerpts and CC BY-SA 4.0 for full-surah recordings; verify the individual asset page.",
        commercial_use="Follow the exact license and attribution/share-alike conditions on each recording page.",
        url="https://maqamat.dev/",
        citation="Maqamat.dev open recitations index.",
        limitations="Useful for vocal intonation/ornament robustness only when rights and labels are verified; not an Arabic instrumental music corpus.",
    ),
    DatasetResource(
        name="Ottoman Turkish Makam Recognition (OTMM / MORTY)",
        category="derived-pitch-features-cross-tradition",
        contents="Research repository describes 50 recordings for each of 20 Ottoman-Turkish makams and provides predominant-melody pitch tracks/features rather than redistributing source audio.",
        labels="Turkish makam labels; not Arabic maqam ground truth.",
        license="CC BY-NC-SA 4.0 for the distributed research material.",
        commercial_use="Non-commercial/share-alike only; use as cross-tradition research, not unrestricted commercial training.",
        url="https://github.com/MTG/otmm_makam_recognition_dataset",
        citation="Open Turkish Makam Recognition / MORTY research dataset.",
        limitations="Different modal tradition and notation; do not merge its labels into the Arabic maqam label space without expert mapping.",
    ),
    DatasetResource(
        name="Arab Music Improvisation Corpus for Research (AMICOR)",
        category="symbolic-music-sequences",
        contents="About 7,000 parallel symbolic musical sentences across eight maqam-based sub-datasets, with processed text and MATLAB representations; some example audio/video files are included separately.",
        labels="Maqam-specific scale-degree sequences and durations; the MATLAB representation preserves unquantized durations and wider register.",
        license="No LICENSE file was found in the public repository README/contents; request permission from the authors before reuse.",
        commercial_use="Do not redistribute or use commercially until the authors grant a suitable license.",
        url="https://github.com/FadiGhawanmeh/AMICOR",
        citation="Al-Ghawanmeh, Jensenius and Smaïli, Arab Music Improvisation Corpus for Research (AMICOR), manuscript submitted 2023.",
        limitations="Primarily symbolic parallel sequences, not a full raw-audio corpus and not timestamped polyphonic note annotations; it may support separate symbolic-sequence research after licensing is clarified.",
    ),
    DatasetResource(
        name="Arab Music Improvisation Corpus for Research (AMICOR)",
        category="symbolic-music-sequences",
        contents="About 7,000 parallel symbolic musical sentences across eight maqam-based sub-datasets, with processed text and MATLAB representations; separate illustrative audio/video examples are included.",
        labels="Maqam-specific scale-degree sequences and durations; the MATLAB representation preserves unquantized durations and a wider register.",
        license="No LICENSE file is present in the public repository; request permission from the authors before reuse.",
        commercial_use="Do not redistribute or use commercially until the authors grant suitable rights.",
        url="https://github.com/FadiGhawanmeh/AMICOR",
        citation="Al-Ghawanmeh, Jensenius and Smaïli, Arab Music Improvisation Corpus for Research (AMICOR), manuscript submitted 2023.",
        limitations="Primarily symbolic sequences, not a full raw-audio corpus or timestamped polyphonic-note labels. It can support separate symbolic-sequence research after licensing is clarified.",
    ),
    DatasetResource(
        name="Maqam World Iqa' and Jins indexes",
        category="musicological-reference-and-remote-media",
        contents="Educational indexes of rhythmic cycles and ajnas with notation and remote examples.",
        labels="Iqa' and jins terminology and theoretical descriptions.",
        license="No blanket redistribution license for third-party audio or notation is assumed.",
        commercial_use="Link to the original pages; do not mirror media without permission.",
        url="https://www.maqamworld.com/",
        citation="Maqam World, Iqa' and Jins indexes.",
        limitations="Useful taxonomy and annotation guidance, not an open downloadable training corpus.",
    ),
)


def format_dataset_catalog() -> str:
    """Return a readable list with licenses and known coverage limits."""
    lines = ["AMID Arabic music data catalog", "=" * 31]
    for item in DATASETS:
        lines.extend(
            [
                "",
                item.name,
                f"  Type: {item.category}",
                f"  Contents: {item.contents}",
                f"  Labels: {item.labels}",
                f"  License: {item.license}",
                f"  Commercial use: {item.commercial_use}",
                f"  Source: {item.url}",
                f"  Limitations: {item.limitations}",
            ]
        )
    return "\n".join(lines)
