from midi_transformer import theory


def test_reference_catalog_fetches_realizations_per_starting_note(monkeypatch):
    requested = []

    def fake_fetch(url, *, timeout):
        requested.append(url)
        return {"url": url}

    monkeypatch.setattr(theory, "_fetch_json", fake_fetch)
    tuning_payload = {
        "count": 1,
        "data": [
            {
                "tuningSystem": {"idName": "example_tuning"},
                "startingNotes": {"idNames": ["rast", "yegah"]},
            }
        ],
    }

    realizations, errors = theory._fetch_tuning_realizations(
        tuning_payload, timeout=2.0
    )

    assert not errors
    assert set(realizations) == {"example_tuning/rast", "example_tuning/yegah"}
    assert len(requested) == 4
    assert any("includeMaqamDegrees=true" in url for url in requested)
    assert any("includeJinsDegrees=true" in url for url in requested)


def test_catalog_writer_preserves_arabic_text(tmp_path):
    catalog = {
        "archive": "DiArMaqAr",
        "data": {"maqamat": [{"displayNameAr": "مقام راست"}]},
    }
    output = theory.write_reference_catalog(catalog, tmp_path / "catalog.json")
    saved = output.read_text(encoding="utf-8")

    assert "مقام راست" in saved
