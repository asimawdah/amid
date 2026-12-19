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


def fetch_reference_catalog(
    *,
    timeout: float = 30.0,
    include_sources: bool = True,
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
