"""CLI entrypoints for the burn-in subtitle checker."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import config
from .subtitle_extractor import ExtractionError, extract_subtitles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Burn-in subtitle checker CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser(
        "extract-subtitles",
        help="Sample subtitle frames from a video using transcript timestamps.",
    )
    extract_parser.add_argument(
        "--video",
        required=True,
        help="Path to the input video file.",
    )
    extract_parser.add_argument(
        "--transcript",
        required=True,
        help="Path to the transcript JSON produced by Module 1 or a compatible file.",
    )
    extract_parser.add_argument(
        "--output-dir",
        default=str(config.DEFAULT_OUTPUT_DIR),
        help="Directory where OCR artifacts will be written.",
    )
    extract_parser.add_argument(
        "--ocr-language",
        default=config.DEFAULT_OCR_LANGUAGE,
        help="Tesseract language value, for example eng or hin+kan+eng.",
    )
    extract_parser.add_argument(
        "--crop-ratio",
        type=float,
        default=config.DEFAULT_SUBTITLE_CROP_RATIO,
        help="Bottom crop ratio used to isolate the subtitle band.",
    )
    extract_parser.add_argument(
        "--sample-interval",
        type=float,
        default=config.DEFAULT_SAMPLE_INTERVAL_SECONDS,
        help="Seconds between sampled frames inside a continuous speech span.",
    )
    extract_parser.add_argument(
        "--max-gap",
        type=float,
        default=config.DEFAULT_SPAN_GAP_THRESHOLD_SECONDS,
        help="Maximum silence gap for merging transcript segments into one span.",
    )
    extract_parser.add_argument(
        "--no-save-crops",
        action="store_true",
        help="Disable writing debug crop images.",
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "extract-subtitles":
        try:
            result = extract_subtitles(
                video_path=args.video,
                transcript_path=args.transcript,
                output_dir=args.output_dir,
                crop_ratio=args.crop_ratio,
                ocr_language=args.ocr_language,
                max_gap=args.max_gap,
                sample_interval=args.sample_interval,
                save_debug_crops=not args.no_save_crops,
            )
        except KeyboardInterrupt:
            print("Subtitle extraction interrupted by user.")
            return 130
        except ExtractionError as exc:
            print(f"Error: {exc}")
            return 1

        output_dir = Path(args.output_dir)
        print("Subtitle extraction completed successfully.")
        print(f"Video: {result.source_video}")
        print(f"Transcript: {result.transcript_path}")
        print(f"OCR language: {result.ocr_language}")
        print(f"Spans: {len(result.spans)}")
        print(f"JSON: {output_dir / config.DEFAULT_RESULT_FILENAME}")
        if result.debug_directory:
            print(f"Debug crops: {result.debug_directory}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
