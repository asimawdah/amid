"""AMID command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from midi_transformer import __version__
from midi_transformer.maqam import SCALES
from midi_transformer.transcriber import transcribe_audio


def _build_convert_parser(subparsers):
    parser = subparsers.add_parser(
        "convert",
        help="Convert audio to editable MIDI and analyze maqam/rhythm by default.",
    )
    parser.add_argument("input", help="Input audio file.")
    parser.add_argument("output", help="Output MIDI file (.mid).")
    parser.add_argument(
        "--maqam", choices=["auto", *sorted(SCALES)], default="auto",
        help="Default: automatically estimate maqam while preserving original notes.",
    )
    parser.add_argument("--tonic", default="C")
    parser.add_argument("--minimum-note-length", type=float, default=80.0, metavar="MS")
    parser.add_argument("--onset-threshold", type=float, default=0.5)
    parser.add_argument("--frame-threshold", type=float, default=0.3)
    parser.add_argument("--separate", action="store_true", help="Run Demucs source separation first.")
    parser.add_argument("--drums", action="store_true", help="Add a percussion MIDI track.")
    parser.add_argument("--drum-style", choices=["western", "arabic"], default="western")
    parser.add_argument("--drum-engine", choices=["auto", "drumscript", "heuristic"], default="auto")
    parser.add_argument("--demucs-model", default="htdemucs")
    parser.add_argument("--device", help="Demucs device, for example cpu or cuda.")
    parser.add_argument("--no-auto-analysis", action="store_true", help="Skip the default JSON rhythm/MIDI analysis report.")
    parser.add_argument("--analysis-report", help="Custom path for the JSON analysis report.")
    parser.add_argument("--arabic-model", help="Optional trained AMID Arabic model checkpoint (.pt).")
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
            auto_analysis=not args.no_auto_analysis,
            analysis_report_path=args.analysis_report,
            arabic_model_path=args.arabic_model,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, OSError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1
    print(f"Created MIDI: {output}")
    return 0


def _run_analyze_midi(args) -> int:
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
    print("Candidates are not definitive musicological identifications.")
    return 0


def _run_analyze_audio(args) -> int:
    try:
        from midi_transformer.audio_analysis import analyze_audio_file, write_analysis_report
        report = analyze_audio_file(args.input)
        if args.model:
            from midi_transformer.model_inference import analyze_with_trained_model
            report["arabic_model"] = analyze_with_trained_model(args.input, args.model)
        if args.output:
            write_analysis_report(report, args.output)
        print(f"Tempo: {report['tempo_bpm']} BPM")
        print("Iqa' candidates:")
        for candidate in report["iqa_candidates"]:
            print(f"  {candidate['name']}: similarity {candidate['score']:.1%}")
        if args.output:
            print(f"Report: {args.output}")
        else:
            print(json.dumps(report, ensure_ascii=False, indent=2))
    except (ImportError, FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_features(args) -> int:
    try:
        import numpy as np
        from midi_transformer.audio_analysis import extract_sequence_features

        output = Path(args.output).expanduser()
        if output.suffix.lower() != ".npy":
            raise ValueError("Feature output must use the .npy extension.")
        features = extract_sequence_features(args.input)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, features)
        annotation_path = Path(args.annotation_output).expanduser() if args.annotation_output else output.with_suffix(".json")
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        template = {
            "sample_rate": 22050,
            "hop_length": 512,
            "maqam": None,
            "jins": None,
            "iqa": None,
            "segments": [],
            "ornaments": [],
            "modulations": [],
            "pitch_contour": [],
            "percussion_events": [],
            "percussion_annotations_complete": False,
            "rhythm_annotations_complete": False,
            "beat_times": [],
            "downbeat_times": [],
            "provenance": {
                "audio_source": str(Path(args.input).expanduser()),
                "source_url": "",
                "source_doi": "",
                "license": "",
                "rights_status": "UNVERIFIED",
                "rights_evidence": "",
                "commercial_use": "unknown",
                "attribution": "",
                "annotator_ids": [],
                "annotation_notes": "",
            },
        }
        annotation_path.write_text(
            json.dumps(template, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Features: {output} shape={features.shape}")
        print(f"Annotation template: {annotation_path}")
    except (ImportError, FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_train(args) -> int:
    try:
        from midi_transformer.training import train_model, validate_training_manifest

        validation = validate_training_manifest(
            args.manifest, commercial_use=args.commercial_use
        )
        print(
            f"Validated {validation['recordings']} recordings, "
            f"{validation['independent_groups']} independent groups, "
            f"{validation['feature_dim']} features."
        )
        result = train_model(
            args.manifest,
            args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
            commercial_use=args.commercial_use,
        )
        print(f"Saved model: {result['model_path']}")
        print(f"Device: {result['device']}")
        print(f"Best validation loss: {result['best_validation_loss']}")
        print(f"Held-out test recordings: {result['test_recordings']}")
        if result["test_metrics"] is not None:
            print(f"Held-out test loss: {result['test_loss']}")
            print(json.dumps(result["test_metrics"], ensure_ascii=False, indent=2))
        else:
            print("No usable labels were available in the untouched test split.", file=sys.stderr)
        print(f"Model reuse scope: {result['provenance']['model_reuse_scope']}")
        print(json.dumps(result["history"][-1], ensure_ascii=False, indent=2))
        if result["unseen_test_labels"]:
            print(
                "Unseen test-only labels (excluded from model vocabulary): "
                + json.dumps(result["unseen_test_labels"], ensure_ascii=False),
                file=sys.stderr,
            )
        if result["unseen_validation_labels"]:
            print(
                "Unseen validation-only labels (excluded from model vocabulary): "
                + json.dumps(result["unseen_validation_labels"], ensure_ascii=False),
                file=sys.stderr,
            )
    except (ImportError, FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_validate_corpus(args) -> int:
    try:
        from midi_transformer.corpus import validate_corpus_manifest
        report = validate_corpus_manifest(
            args.manifest,
            commercial_use=args.commercial_use,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_datasets(_args) -> int:
    from midi_transformer.datasets import format_dataset_catalog
    print(format_dataset_catalog())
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


def _run_theory_export(args) -> int:
    try:
        from midi_transformer.theory import fetch_reference_catalog, write_reference_catalog
        catalog = fetch_reference_catalog(
            timeout=args.timeout,
            include_sources=not args.no_sources,
            include_realizations=args.include_realizations,
            max_contexts=None if args.all_contexts else args.max_contexts,
        )
        output = write_reference_catalog(catalog, args.output)
        print(f"DiArMaqAr catalogue: {output}")
        print(f"Complete: {catalog['complete']}")
        for name, payload in catalog["data"].items():
            count = payload.get("count") if isinstance(payload, dict) else None
            print(f"  {name}: {count if count is not None else 'retrieved'}")
        if catalog["errors"]:
            for name, error in catalog["errors"].items():
                print(f"  warning {name}: {error}", file=sys.stderr)
        print("Review the archive's current license and rights before redistribution or commercial training.")
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        print(f"amid: error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_maqamat(_args) -> int:
    print("Available maqam and scale templates:")
    for key, profile in sorted(SCALES.items()):
        print(f"{key:<16} {profile.name:<16} [{profile.family}] {profile.description}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amid",
        description="AMID — audio-to-MIDI transcription and Arabic music analysis.",
        epilog=(
            "Quick start: amid song.mp3 song.mid\n"
            "Training workflow: amid features recording.wav --output features/recording.npy\n"
            "                 amid train --manifest manifest.csv --output models/arabic.pt"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    _build_convert_parser(subparsers)

    midi_analysis = subparsers.add_parser("analyze", help="Analyze likely maqamat from a MIDI file.")
    midi_analysis.add_argument("input", help="Input MIDI file.")
    midi_analysis.add_argument("--top", type=int, default=5)
    midi_analysis.set_defaults(handler=_run_analyze_midi)

    audio_analysis = subparsers.add_parser("analyze-audio", help="Estimate tempo, beat grid and iqa' from audio.")
    audio_analysis.add_argument("input", help="Input audio file.")
    audio_analysis.add_argument("--output", help="Optional JSON report path.")
    audio_analysis.add_argument("--model", help="Optional trained AMID Arabic model checkpoint (.pt).")
    audio_analysis.set_defaults(handler=_run_analyze_audio)

    features = subparsers.add_parser("features", help="Extract microtonal CQT features and annotation template.")
    features.add_argument("input", help="Permission-cleared source recording.")
    features.add_argument("--output", required=True, help="Output .npy feature matrix.")
    features.add_argument("--annotation-output", help="Optional output annotation JSON template.")
    features.set_defaults(handler=_run_features)

    train = subparsers.add_parser("train", help="Train the temporal Arabic maqam/jins/modulation/ornament/percussion/rhythm model.")
    train.add_argument("--manifest", required=True, help="CSV manifest with feature_path and annotation_path.")
    train.add_argument("--output", default="models/arabic-sequence.pt")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--validation-fraction", type=float, default=0.2)
    train.add_argument("--test-fraction", type=float, default=0.15)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--commercial-use", action="store_true",
        help="Require every corpus recording to permit commercial model training.",
    )
    train.set_defaults(handler=_run_train)

    corpus_check = subparsers.add_parser(
        "validate-corpus", help="Validate the corpus manifest, data provenance and reuse scope."
    )
    corpus_check.add_argument("--manifest", required=True)
    corpus_check.add_argument(
        "--commercial-use", action="store_true",
        help="Require every source to permit commercial model training.",
    )
    corpus_check.set_defaults(handler=_run_validate_corpus)

    datasets = subparsers.add_parser("datasets", help="List known Arabic music datasets and their licenses.")
    datasets.set_defaults(handler=_run_datasets)

    theory = subparsers.add_parser("theory", help="Sync musicological Arabic maqam reference data.")
    theory_commands = theory.add_subparsers(dest="theory_command", required=True)
    theory_export = theory_commands.add_parser("export", help="Export bilingual DiArMaqAr maqam/jins/tuning/source catalogues.")
    theory_export.add_argument("--output", default="data/reference/diarmaqar.json")
    theory_export.add_argument("--timeout", type=float, default=30.0)
    theory_export.add_argument("--no-sources", action="store_true")
    theory_export.add_argument("--include-realizations", action="store_true", help="Fetch maqam/jins realizations by tuning system and starting note.")
    theory_export.add_argument("--max-contexts", type=int, default=8, help="Maximum tuning/start-note contexts to fetch (default: 8).")
    theory_export.add_argument("--all-contexts", action="store_true", help="Fetch every tuning/start-note context; may make hundreds of API requests.")
    theory_export.set_defaults(handler=_run_theory_export)

    separate = subparsers.add_parser("separate", help="Separate a recording into audio stems.")
    separate.add_argument("input", help="Input audio file.")
    separate.add_argument("--output-dir", default="stems")
    separate.add_argument("--model", default="htdemucs")
    separate.add_argument("--device", help="Demucs device, for example cpu or cuda.")
    separate.add_argument("--jobs", type=int)
    separate.set_defaults(handler=_run_separate)

    maqamat = subparsers.add_parser("maqamat", help="List built-in maqam and scale templates.")
    maqamat.set_defaults(handler=_run_maqamat)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    commands = {
        "convert", "analyze", "analyze-audio", "features", "train",
        "datasets", "validate-corpus", "theory", "separate", "maqamat",
    }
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
