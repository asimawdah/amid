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
        limitations="Useful for regional genre and timbre adaptation, not exact-note or maqam supervision.",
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
        license="The API OpenAPI specification declares CC BY-NC-SA 4.0.",
        commercial_use="Non-commercial and ShareAlike obligations apply; obtain permission before commercial reuse.",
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
