"""Read-only synchronization of the Digital Arabic Maqam Archive.

The export contains musicological reference data, never training audio or
verified performance annotations. Data-use terms must be checked upstream.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import json


API_BASE = "https://diarmaqar.net/api"
API_LICENSE = "Upstream terms: verify the current archive data license before reuse."
API_LICENSE_URL = "https://diarmaqar.net/docs/openapi.json"
CATALOG_ENDPOINTS = {
    "maqamat": "/maqamat?includeArabic=true&includeSources=true",
    "ajnas": "/ajnas?includeArabic=true&includeSources=true",
    "tuning_systems": "/tuning-systems?includeArabic=true&includeSources=true",
    "note_names": "/pitch-classes/note-names?includeArabic=true",
    "sources": "/sources?includeArabic=true",
}


def _fetch_json(
    url: str,
    *,
    timeout: float = 30.0,
    max_bytes: int = 50_000_000,
) -> Any:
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


def _records(payload: Any) -> list[dict[str, Any]]:
    """Accept the API's normal data envelope and tolerate plain lists."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        items = payload.get("data", payload.get("items", []))
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
    return []


def _context_pairs(tuning_payload: Any) -> list[tuple[str, str]]:
    """Return each tuning-system/start-note context once, in API order."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for record in _records(tuning_payload):
        tuning = record.get("tuningSystem") or {}
        tuning_id = tuning.get("idName") or tuning.get("id")
        starting_notes = (record.get("startingNotes") or {}).get("idNames", [])
        if not tuning_id or not isinstance(starting_notes, list):
            continue
        for note in starting_notes:
            if not isinstance(note, str) or not note:
                continue
            pair = (str(tuning_id), note)
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)
    return pairs


def _fetch_tuning_realizations(
    tuning_payload: Any,
    *,
    timeout: float = 30.0,
    max_contexts: int | None = 8,
) -> tuple[dict[str, Any], dict[str, str], dict[str, int]]:
    """Fetch the archive's official maqamat and ajnas context endpoints.

    The endpoint contract documents includeOctaveRenderings and transpositions
    for both lists. It does not define an includeJinsDegrees flag; jins degree
    data are part of the returned response shape.
    """
    if max_contexts is not None and max_contexts < 1:
        raise ValueError("max_contexts must be positive or None.")

    pairs = _context_pairs(tuning_payload)
    selected = pairs if max_contexts is None else pairs[:max_contexts]
    realizations: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for tuning_id, note in selected:
        key = f"{tuning_id}/{note}"
        base = (
            f"/tuning-systems/{quote(tuning_id, safe='')}/"
            f"{quote(note, safe='')}"
        )
        # These query options are documented by DiArMaqAr for the context
        # listing endpoints. Keep the Jins options within the published API.
        endpoints = {
            "maqamat": (
                base
                + "/maqamat?includeArabic=true&includeMaqamDegrees=true"
                + "&includeDegreeDetails=true&includeTranspositions=true"
                + "&includeOctaveRenderings=true"
            ),
            "ajnas": (
                base
                + "/ajnas?includeArabic=true&includeTranspositions=true"
                + "&includeOctaveRenderings=true"
            ),
        }
        context: dict[str, Any] = {}
        for kind, endpoint in endpoints.items():
            try:
                context[kind] = _fetch_json(API_BASE + endpoint, timeout=timeout)
            except (RuntimeError, ValueError) as exc:
                errors[f"{key}:{kind}"] = str(exc)
        realizations[key] = context

    coverage = {
        "available_contexts": len(pairs),
        "requested_contexts": len(selected),
        "exported_contexts": sum(
            1 for item in realizations.values() if item
        ),
        "omitted_contexts": max(0, len(pairs) - len(selected)),
    }
    return realizations, errors, coverage


def _payload_count(payload: Any) -> int | None:
    if isinstance(payload, dict):
        count = payload.get("count")
        if isinstance(count, int):
            return count
        return len(_records(payload))
    if isinstance(payload, list):
        return len(payload)
    return None


def fetch_reference_catalog(
    *,
    timeout: float = 30.0,
    include_sources: bool = True,
    include_realizations: bool = False,
    max_contexts: int | None = 8,
) -> dict[str, Any]:
    """Fetch bilingual lists and optionally their tuning-specific realizations."""
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero.")
    if max_contexts is not None and max_contexts < 1:
        raise ValueError("max_contexts must be positive or None.")

    endpoints = dict(CATALOG_ENDPOINTS)
    if not include_sources:
        endpoints.pop("sources", None)

    data: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name, endpoint in endpoints.items():
        try:
            data[name] = _fetch_json(API_BASE + endpoint, timeout=timeout)
        except (RuntimeError, ValueError) as exc:
            errors[name] = str(exc)

    coverage: dict[str, int] | None = None
    if include_realizations and "tuning_systems" in data:
        realizations, realization_errors, coverage = _fetch_tuning_realizations(
            data["tuning_systems"],
            timeout=timeout,
            max_contexts=max_contexts,
        )
        data["realizations_by_tuning_context"] = realizations
        errors.update(realization_errors)

    counts = {
        name: _payload_count(data.get(name))
        for name in ("maqamat", "ajnas", "tuning_systems", "note_names", "sources")
        if name in data
    }
    return {
        "schema_version": 2,
        "archive": "Digital Arabic Maqām Archive (DiArMaqAr)",
        "api_base": API_BASE,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "license": API_LICENSE,
        "license_url": API_LICENSE_URL,
        "usage_notice": (
            "Reference data only; not audio or verified performance ground truth. "
            "Check the archive's current terms and the rights of every source before "
            "redistribution, model training or commercial use."
        ),
        "includes_tuning_context_realizations": include_realizations,
        "realization_coverage": coverage,
        "record_counts": counts,
        "complete": bool(data) and not errors,
        "errors": errors,
        "data": data,
    }


def write_reference_catalog(
    catalog: dict[str, Any], output_path: str | Path
) -> Path:
    """Write bilingual JSON without transliterating or dropping Arabic script."""
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
