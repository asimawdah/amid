"""Read-only synchronization of the Digital Arabic Maqam Archive catalogue.

The exported archive is reference data, not training audio or ground-truth
performance annotation. Its upstream license is non-commercial/share-alike.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import quote
import json


API_BASE = "https://diarmaqar.net/api"
API_LICENSE = "CC BY-NC-SA 4.0"
CATALOG_ENDPOINTS = {
    "maqamat": "/maqamat?includeArabic=true&includeSources=true",
    "ajnas": "/ajnas?includeArabic=true&includeSources=true",
    "tuning_systems": "/tuning-systems?includeArabic=true&includeSources=true",
    "note_names": "/pitch-classes/note-names?includeArabic=true",
    "sources": "/sources?includeArabic=true",
    "statistics": "/statistics",
}


def _fetch_json(url: str, *, timeout: float = 30.0, max_bytes: int = 50_000_000) -> Any:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "AMID-Arabic-Music-Research/0.3",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_bytes:
                raise ValueError(f"Archive response is too large: {url}")
            payload = response.read(max_bytes + 1)
    except HTTPError as exc:
        raise RuntimeError(
            f"DiArMaqAr returned HTTP {exc.code} for {url}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            f"Could not connect to DiArMaqAr ({url}): {exc.reason}"
        ) from exc

    if len(payload) > max_bytes:
        raise ValueError(f"Archive response exceeded {max_bytes} bytes: {url}")
    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"DiArMaqAr returned invalid UTF-8 JSON: {url}") from exc




def _fetch_tuning_realizations(tuning_payload: Any, *, timeout: float) -> tuple[dict[str, Any], dict[str, str]]:
    """Fetch maqam and jins realizations for every advertised tuning context.

    A tuning system may be defined from more than one starting note. The
    context endpoints return concrete realizable maqamat/ajnas and detailed
    degrees, which are richer than the archive's compact top-level index.
    """
    if not isinstance(tuning_payload, dict):
        raise ValueError("DiArMaqAr tuning-systems response is not an object.")
    systems = tuning_payload.get("data", [])
    if not isinstance(systems, list):
        raise ValueError("DiArMaqAr tuning-systems data is not a list.")

    realizations: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for record in systems:
        if not isinstance(record, dict):
            continue
        tuning = record.get("tuningSystem") or {}
        tuning_id = tuning.get("idName") or tuning.get("id")
        starting_notes = (record.get("startingNotes") or {}).get("idNames", [])
        if not tuning_id or not isinstance(starting_notes, list):
            continue
        for note in starting_notes:
            if not note:
                continue
            key = f"{tuning_id}/{note}"
            base = (
                f"/tuning-systems/{quote(str(tuning_id), safe='')}/"
                f"{quote(str(note), safe='')}"
            )
            endpoints = {
                "maqamat": base + "/maqamat?includeArabic=true&includeMaqamDegrees=true&includeDegreeDetails=true&includeTranspositions=true&includeOctaveRenderings=true",
                "ajnas": base + "/ajnas?includeArabic=true&includeJinsDegrees=true&includeDegreeDetails=true&includeTranspositions=true&includeOctaveRenderings=true",
            }
            realizations[key] = {}
            for kind, endpoint in endpoints.items():
                try:
                    realizations[key][kind] = _fetch_json(
                        API_BASE + endpoint, timeout=timeout
                    )
                except (RuntimeError, ValueError) as exc:
                    errors[f"{key}:{kind}"] = str(exc)
            if not realizations[key]:
                realizations.pop(key, None)

    return realizations, errors


def fetch_reference_catalog(
    *,
    timeout: float = 30.0,
    include_sources: bool = True,
    include_realizations: bool = False,
) -> dict[str, Any]:
    """Fetch Arabic/English reference catalogues and retain API provenance."""
    endpoints = dict(CATALOG_ENDPOINTS)
    if not include_sources:
        endpoints.pop("sources", None)

    data: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name, endpoint in endpoints.items():
        url = API_BASE + endpoint
        try:
            data[name] = _fetch_json(url, timeout=timeout)
        except (RuntimeError, ValueError) as exc:
            errors[name] = str(exc)

    if include_realizations and "tuning_systems" in data:
        try:
            realizations, realization_errors = _fetch_tuning_realizations(
                data["tuning_systems"], timeout=timeout
            )
            data["realizations_by_tuning_context"] = realizations
            errors.update(realization_errors)
        except (RuntimeError, ValueError) as exc:
            errors["realizations_by_tuning_context"] = str(exc)

    # A partial reference dump is useful, but it must never silently look complete.
    if not data:
        raise RuntimeError(
            "No DiArMaqAr reference endpoints could be retrieved. "
            + "; ".join(errors.values())
        )

    return {
        "schema_version": 1,
        "archive": "Digital Arabic Maqam Archive (DiArMaqAr)",
        "api_base": API_BASE,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "license": API_LICENSE,
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "usage_notice": (
            "Reference data only; not audio, not performance ground truth, "
            "and not automatically licensed for commercial reuse."
        ),
        "includes_tuning_context_realizations": include_realizations,
        "complete": not errors,
        "errors": errors,
        "data": data,
    }


def write_reference_catalog(
    catalog: dict[str, Any], output_path: str | Path
) -> Path:
    """Write bilingual JSON catalogue as UTF-8 without losing Arabic script."""
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
