"""Command-line interface for MIDI Transformer."""

from __future__ import annotations

import argparse
import sys

from midi_transformer.maqam import SCALES
from midi_transformer.transcriber import transcribe_audio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="midi-transformer",
        description="Convert audio recordings into editable MIDI files.",
    )
    parser.add_argument("input", help="Input audio file (for example WAV, MP3, or FLAC).")
    parser.add_argument("output", help="Output .mid file path.")
    parser.add_argument(
        "--maqam",
        "--scale",
        dest="maqam",
        choices=sorted(SCALES),
        help="Optional Arabic maqam or Western scale. Omit to preserve chromatic notes.",
    )
    parser.add_argument("--tonic", default="C", help="Scale tonic, for example C, D, F#, or Bb (default: C).")
    parser.add_argument(
        "--minimum-note-length",
        type=float,
        default=80.0,
        metavar="MS",
        help="Ignore detected notes shorter than this duration (default: 80 ms).",
    )
    parser.add_argument("--onset-threshold", type=float, default=0.5)
    parser.add_argument("--frame-threshold", type=float, default=0.3)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the output file if it already exists.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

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
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"midi-transformer: error: {exc}", file=sys.stderr)
        return 1

    print(f"Created MIDI: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
