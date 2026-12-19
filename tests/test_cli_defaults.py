from midi_transformer.cli import build_parser


def test_conversion_defaults_to_automatic_analysis():
    args = build_parser().parse_args(["convert", "song.wav", "song.mid"])
    assert args.maqam == "auto"
    assert args.no_auto_analysis is False



def test_theory_export_defaults_to_bounded_contexts():
    args = build_parser().parse_args(
        ["theory", "export", "--include-realizations", "--output", "catalog.json"]
    )
    assert args.command == "theory"
    assert args.theory_command == "export"
    assert args.include_realizations is True
    assert args.max_contexts == 8
    assert args.all_contexts is False



def test_theory_export_can_request_every_tuning_context():
    args = build_parser().parse_args(
        ["theory", "export", "--include-realizations", "--all-contexts"]
    )
    assert args.all_contexts is True



def test_train_exposes_strict_commercial_rights_option():
    args = build_parser().parse_args(
        ["train", "--manifest", "manifest.csv", "--commercial-use"]
    )
    assert args.commercial_use is True


def test_validate_corpus_command_is_available():
    args = build_parser().parse_args(
        ["validate-corpus", "--manifest", "manifest.csv", "--commercial-use"]
    )
    assert args.command == "validate-corpus"
    assert args.commercial_use is True



def test_train_defaults_to_separate_validation_and_test_fractions():
    args = build_parser().parse_args(
        ["train", "--manifest", "manifest.csv"]
    )
    assert args.validation_fraction == 0.2
    assert args.test_fraction == 0.15
