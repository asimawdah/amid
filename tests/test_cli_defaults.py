from midi_transformer.cli import build_parser


def test_conversion_defaults_to_automatic_analysis():
    args = build_parser().parse_args(["convert", "song.wav", "song.mid"])
    assert args.maqam == "auto"
    assert args.no_auto_analysis is False
