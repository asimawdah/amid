"""Corpus-manifest and rights-provenance validation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = (
    "recording_id",
    "group_id",
    "feature_path",
    "annotation_path",
    "license",
    "rights_status",
    "rights_evidence",
    "commercial_use",
    "attribution",
)
RIGHTS_STATUSES = {
    "verified_open_license",
    "permission_granted",
    "public_domain",
    "research_only",
}
COMMERCIAL_VALUES = {"allowed", "not_allowed"}


def validate_corpus_manifest(
    manifest_path: str | Path,
    *,
    commercial_use: bool = False,
) -> dict[str, Any]:
    """Validate file paths and explicit data rights before any model training.

    Each row must identify the recording/source, the responsible group for
    leakage-free splitting, a license/permission basis, and whether commercial
    model training is allowed. This is a metadata gate, not legal advice or
    an independent verification of the evidence URL.
    """
    manifest = Path(manifest_path).expanduser()
    if not manifest.is_file():
        raise FileNotFoundError(f"Corpus manifest not found: {manifest}")

    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        missing_headers = sorted(set(REQUIRED_FIELDS) - headers)
        if missing_headers:
            raise ValueError(
                "Corpus manifest is missing required provenance columns: "
                + ", ".join(missing_headers)
            )
        rows = list(reader)

    if not rows:
        raise ValueError("Corpus manifest contains no recordings.")

    groups: set[str] = set()
    recording_ids: set[str] = set()
    feature_paths: set[Path] = set()
    annotation_paths: set[Path] = set()
    rights_counts: dict[str, int] = {}
    license_counts: dict[str, int] = {}
    sources_without_url = 0

    for row_number, row in enumerate(rows, start=2):
        def required(field: str) -> str:
            value = (row.get(field) or "").strip()
            if not value:
                raise ValueError(
                    f"Corpus manifest row {row_number} is missing '{field}'."
                )
            return value

        recording_id = required("recording_id")
        group_id = required("group_id")
        feature_path = required("feature_path")
        annotation_path = required("annotation_path")
        license_name = required("license")
        rights_status = required("rights_status").lower()
        rights_evidence = required("rights_evidence")
        commercial = required("commercial_use").lower()
        attribution = required("attribution")

        if recording_id in recording_ids:
            raise ValueError(f"Duplicate recording_id '{recording_id}' at row {row_number}.")
        recording_ids.add(recording_id)

        if rights_status not in RIGHTS_STATUSES:
            raise ValueError(
                f"Row {row_number} ({recording_id}) has unsupported rights_status "
                f"'{rights_status}'. Choose one of {sorted(RIGHTS_STATUSES)}."
            )
        if commercial not in COMMERCIAL_VALUES:
            raise ValueError(
                f"Row {row_number} ({recording_id}) must set commercial_use "
                "to 'allowed' or 'not_allowed'."
            )
        if rights_status == "research_only" and commercial != "not_allowed":
            raise ValueError(
                f"Row {row_number} ({recording_id}) marked research_only must "
                "also set commercial_use=not_allowed."
            )
        if commercial_use and commercial != "allowed":
            raise ValueError(
                f"Commercial training was requested, but row {row_number} "
                f"({recording_id}) is marked commercial_use={commercial}."
            )

        source_url = (row.get("source_url") or "").strip()
        source_doi = (row.get("source_doi") or "").strip()
        if not source_url and not source_doi:
            raise ValueError(
                f"Row {row_number} ({recording_id}) needs source_url or source_doi."
            )

        for field, relative in (
            ("feature_path", feature_path),
            ("annotation_path", annotation_path),
        ):
            path = (manifest.parent / relative).resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    f"Corpus manifest row {row_number}: {field} does not exist: {path}"
                )
            seen = feature_paths if field == "feature_path" else annotation_paths
            if path in seen:
                raise ValueError(
                    f"Duplicate {field} '{relative}' at row {row_number}; "
                    "each recording needs its own feature and annotation file."
                )
            seen.add(path)

        groups.add(group_id)
        rights_counts[rights_status] = rights_counts.get(rights_status, 0) + 1
        license_counts[license_name] = license_counts.get(license_name, 0) + 1
        if not source_url:
            sources_without_url += 1

    all_commercially_cleared = all(
        (row.get("commercial_use") or "").strip().lower() == "allowed"
        for row in rows
    )
    return {
        "manifest": str(manifest.resolve()),
        "recordings": len(rows),
        "independent_groups": len(groups),
        "rights_status_counts": dict(sorted(rights_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "all_recordings_commercially_cleared": all_commercially_cleared,
        "model_reuse_scope": (
            "commercial use only if separately permitted by every source license"
            if all_commercially_cleared
            else "research/non-commercial pending a separate rights review"
        ),
        "sources_without_url_but_with_doi": sources_without_url,
        "commercial_training_requested": commercial_use,
        "notice": (
            "Validation checks declared metadata and local files. It does not "
            "verify license authenticity, performer consent, copyright ownership "
            "or the scope of a model-training permission."
        ),
    }
