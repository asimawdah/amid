from midi_transformer.cli import build_parser


def test_conversion_defaults_to_automatic_analysis():
    args = build_parser().parse_args(["convert", "song.wav", "song.mid"])
    assert args.maqam == "auto"
    assert args.no_auto_analysis is False



def test_theory_export_can_request_full_tuning_contexts():
    args = build_parser().parse_args(
        ["theory", "export", "--include-realizations", "--output", "catalog.json"]
    )
    assert args.command == "theory"
    assert args.theory_command == "export"
    assert args.include_realizations is True
