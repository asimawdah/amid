from midi_transformer import theory


def test_reference_catalog_fetches_documented_realizations_and_limits_contexts(monkeypatch):
    requested = []

    def fake_fetch(url, *, timeout):
        requested.append(url)
        return {"url": url, "count": 3, "data": []}

    monkeypatch.setattr(theory, "_fetch_json", fake_fetch)
    tuning_payload = {
        "count": 2,
        "data": [
            {
                "tuningSystem": {"idName": "example_tuning"},
                "startingNotes": {"idNames": ["rast", "yegah"]},
            }
        ],
    }

    realizations, errors, coverage = theory._fetch_tuning_realizations(
        tuning_payload, timeout=2.0, max_contexts=1
    )

    assert not errors
    assert list(realizations) == ["example_tuning/rast"]
    assert coverage == {
        "available_contexts": 2,
        "requested_contexts": 1,
        "exported_contexts": 1,
        "omitted_contexts": 1,
    }
    assert len(requested) == 2
    assert any("/maqamat?" in url and "includeMaqamDegrees=true" in url for url in requested)
    assert any("/ajnas?" in url and "includeOctaveRenderings=true" in url for url in requested)
    assert all("includeJinsDegrees" not in url for url in requested)


def test_catalog_does_not_call_undocumented_statistics_endpoint(monkeypatch):
    requested = []

    def fake_fetch(url, *, timeout):
        requested.append(url)
        return {"count": 2, "data": []}

    monkeypatch.setattr(theory, "_fetch_json", fake_fetch)
    catalog = theory.fetch_reference_catalog(include_sources=False)

    assert catalog["complete"] is True
    assert "statistics" not in catalog["data"]
    assert all(not url.endswith("/statistics") for url in requested)
    assert catalog["record_counts"]["maqamat"] == 2


def test_invalid_context_limit_is_rejected():
    try:
        theory._fetch_tuning_realizations({}, max_contexts=0)
    except ValueError as exc:
        assert "max_contexts" in str(exc)
    else:
        raise AssertionError("Expected max_contexts=0 to fail")


def test_catalog_writer_preserves_arabic_text(tmp_path):
    catalog = {
        "archive": "DiArMaqAr",
        "data": {"maqamat": [{"displayNameAr": "مقام راست"}]},
    }
    output = theory.write_reference_catalog(catalog, tmp_path / "catalog.json")
    saved = output.read_text(encoding="utf-8")

    assert "مقام راست" in saved
