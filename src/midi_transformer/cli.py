"""AMID command-line interface."""

from __future__ import annotations

import argparse
import sys

from midi_transformer import __version__
from midi_transformer.maqam import SCALES
from midi_transformer.transcriber import transcribe_audio


def _build_convert_parser(subparsers):
    parser = subparsers.add_parser(
        "convert",
        help="Convert an audio recording into an editable MIDI file.",
    )
    parser.add_argument("input", help="Input audio file (WAV, MP3, FLAC, and others supported by the backend).")
    parser.add_argument("output", help="Output Standard MIDI file (.mid).")
    parser.add_argument(
        "--maqam",
        choices=["auto", *sorted(SCALES)],
        help="Analyze automatically or constrain notes to a selected maqam/scale.",
    )
    parser.add_argument(
        "--tonic",
        default="C",
        help="Tonic note, including quarter-tone spellings such as E-half-flat.",
    )
    parser.add_argument("--minimum-note-length", type=float, default=80.0, metavar="MS")
    parser.add_argument("--onset-threshold", type=float, default=0.5)
    parser.add_argument("--frame-threshold", type=float, default=0.3)
    parser.add_argument(
        "--separate",
        action="store_true",
        help="Separate vocals, bass, drums and accompaniment before transcription (requires Demucs).",
    )
    parser.add_argument(
        "--drums",
        action="store_true",
        help="Transcribe percussion into a separate MIDI drum track (best with --separate).",
    )
    parser.add_argument("--drum-style", choices=["western", "arabic"], default="western")
    parser.add_argument("--drum-engine", choices=["auto", "drumscript", "heuristic"], default="auto")
    parser.add_argument("--demucs-model", default="htdemucs")
    parser.add_argument("--device", help="Demucs device, for example cpu or cuda.")
    parser.add_argument("--force", action="store_true", help="Overwrite the output file.")
    parser.set_defaults(handler=_run_convert)
    return parser


def _run_convert(args) -> int:
    try:
        output = transcribe_audio(
            args.input,
            args.output,
            scale_name=args.maqam,
            tonic=args.tonic,
            minimum_note_length_ms=args.minimum_note_length,
            onset_threshold=args.onset_threshold,
            frame_threshold=args.frame_threshold,
            overwrite=args.force,
            separate=args.separate,
            include_drums=args.drums,
            drum_style=args.drum_style,
            demucs_model=args.demucs_model,
            separation_device=args.device,
            drum_engine=args.drum_engine,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1

    print(f"Created MIDI: {output}")
    return 0


def _run_analyze(args) -> int:
    try:
        import pretty_midi
        from midi_transformer.maqam_analysis import analyze_midi_data

        midi_data = pretty_midi.PrettyMIDI(str(args.input))
        candidates = analyze_midi_data(midi_data, top_n=args.top)
    except (ImportError, OSError, ValueError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1

    print("Likely maqam / scale matches (heuristic ranking):")
    for index, candidate in enumerate(candidates, start=1):
        print(
            f"{index:>2}. {candidate.name:<14} {candidate.tonic:<16} "
            f"fit={candidate.score:.1%}  family={candidate.family}"
        )
    print("These are candidate matches, not a definitive musicological identification.")
    return 0


def _run_separate(args) -> int:
    try:
        from midi_transformer.separation import separate_audio

        stems = separate_audio(
            args.input,
            args.output_dir,
            model=args.model,
            device=args.device,
            jobs=args.jobs,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1

    for name, path in stems.items():
        print(f"{name}: {path}")
    return 0


def _run_maqamat(_args) -> int:
    print("Available maqam and scale templates:")
    for key, profile in sorted(SCALES.items()):
        print(f"{key:<16} {profile.name:<16} [{profile.family}] {profile.description}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amid",
        description="AMID — audio-to-MIDI transcription with Arabic maqam support.",
        epilog=(
            "Quick start: amid song.mp3 song.mid\n"
            "Full workflow: amid convert song.mp3 song.mid --separate --drums --drum-style arabic"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    _build_convert_parser(subparsers)

    analyze = subparsers.add_parser("analyze", help="Rank likely maqam and key templates from a MIDI file.")
    analyze.add_argument("input", help="Input MIDI file.")
    analyze.add_argument("--top", type=int, default=5)
    analyze.set_defaults(handler=_run_analyze)

    separate = subparsers.add_parser("separate", help="Separate a recording into audio stems.")
    separate.add_argument("input", help="Input audio file.")
    separate.add_argument("--output-dir", default="stems")
    separate.add_argument("--model", default="htdemucs")
    separate.add_argument("--device", help="Demucs device, for example cpu or cuda.")
    separate.add_argument("--jobs", type=int)
    separate.set_defaults(handler=_run_separate)

    maqamat = subparsers.add_parser("maqamat", help="List built-in maqam and scale profiles.")
    maqamat.set_defaults(handler=_run_maqamat)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    commands = {"convert", "analyze", "separate", "maqamat"}
    if arguments and arguments[0] not in commands and arguments[0] not in {"-h", "--help", "--version"}:
        arguments.insert(0, "convert")

    parser = build_parser()
    args = parser.parse_args(arguments)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
