"""Unit tests for the standalone Module 2 subtitle extractor."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.subtitle_extractor import (
    FrameSample,
    OcrCandidate,
    _comparison_text,
    _visual_difference,
    choose_best_ocr_candidate,
    collapse_samples_into_states,
    compute_sample_timestamps,
    load_transcript,
    merge_transcript_segments,
)


class TranscriptLoadingTests(unittest.TestCase):
    def test_load_transcript_reads_module1_style_json(self) -> None:
        payload = {
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.2, "midpoint": 0.6, "text": "hello"},
                {"id": 1, "start": 1.3, "end": 2.1, "text": "world"},
            ]
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            transcript_path = Path(temp_dir) / "transcript.json"
            transcript_path.write_text(json.dumps(payload), encoding="utf-8")
            segments = load_transcript(transcript_path)

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].midpoint, 0.6)
        self.assertEqual(segments[1].midpoint, 1.7)


class SpanMergingTests(unittest.TestCase):
    def test_small_gaps_are_merged_into_one_span(self) -> None:
        segments = load_transcript_from_payload(
            [
                {"id": 0, "start": 0.0, "end": 1.3, "text": "hello there"},
                {"id": 1, "start": 1.45, "end": 3.2, "text": "we keep talking"},
                {"id": 2, "start": 4.0, "end": 5.0, "text": "next subtitle"},
            ]
        )

        spans = merge_transcript_segments(segments, max_gap=0.2)

        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0].segment_ids, [0, 1])
        self.assertEqual(spans[0].start, 0.0)
        self.assertEqual(spans[0].end, 3.2)


class SamplingTests(unittest.TestCase):
    def test_long_span_uses_multiple_timestamps(self) -> None:
        timestamps = compute_sample_timestamps(0.0, 2.6, sample_interval=0.5, edge_margin=0.1)
        self.assertGreater(len(timestamps), 2)
        self.assertIn(1.3, timestamps)

    def test_short_span_falls_back_to_midpoint(self) -> None:
        timestamps = compute_sample_timestamps(0.0, 0.3, sample_interval=0.5, edge_margin=0.1)
        self.assertEqual(timestamps, [0.15])


class SampleCollapseTests(unittest.TestCase):
    def test_repeated_ocr_outputs_are_collapsed_but_changes_are_kept(self) -> None:
        samples = [
            FrameSample(timestamp=0.4, text="HELLO THERE", confidence=91.0),
            FrameSample(timestamp=0.9, text="HELLO THERE", confidence=88.0),
            FrameSample(timestamp=1.4, text="WE KEEP TALKING", confidence=93.0),
            FrameSample(timestamp=1.9, text="WE KEEP TALKING", confidence=89.0),
        ]

        states = collapse_samples_into_states(samples)

        self.assertEqual(len(states), 2)
        self.assertEqual(states[0].text, "HELLO THERE")
        self.assertEqual(states[0].sample_timestamps, [0.4, 0.9])
        self.assertEqual(states[1].text, "WE KEEP TALKING")

    def test_noisy_ocr_variants_collapse_to_one_state(self) -> None:
        samples = [
            FrameSample(timestamp=65.61, text='f "Udd Gaye" - Ritviz', confidence=72.4),
            FrameSample(timestamp=66.11, text='EEE f "Udd Gaye" - Ritviz ) ] |', confidence=61.89),
            FrameSample(timestamp=66.61, text='= f "Udd Gaye" - Ritviz', confidence=71.67),
        ]

        states = collapse_samples_into_states(samples)

        self.assertEqual(len(states), 1)
        self.assertEqual(states[0].representative_timestamp, 65.61)
        self.assertEqual(states[0].sample_timestamps, [65.61, 66.11, 66.61])


class OcrSelectionTests(unittest.TestCase):
    def test_requested_ocr_language_is_used(self) -> None:
        class FakePytesseract:
            class Output:
                DICT = "DICT"

            def __init__(self) -> None:
                self.langs: list[str] = []

            def image_to_data(self, image: object, lang: str, config: str, output_type: str) -> dict[str, list[str]]:
                self.langs.append(lang)
                return {"text": ["namaste"], "conf": ["87"]}

            def image_to_string(self, image: object, lang: str, config: str) -> str:
                self.langs.append(lang)
                return "namaste"

        fake = FakePytesseract()
        candidate = choose_best_ocr_candidate(
            variants={"gray": object(), "otsu": object()},
            ocr_language="hin+eng",
            pytesseract_module=fake,
        )

        self.assertIsInstance(candidate, OcrCandidate)
        self.assertEqual(candidate.text, "namaste")
        self.assertTrue(all(lang == "hin+eng" for lang in fake.langs))


class UtilityTests(unittest.TestCase):
    def test_comparison_text_removes_edge_noise(self) -> None:
        cleaned = _comparison_text('EEE f "Udd Gaye" - Ritviz ) ] |')
        self.assertEqual(cleaned, 'eee f "udd gaye" - ritviz )')

    def test_visual_difference_detects_repetition(self) -> None:
        self.assertEqual(_visual_difference([10, 10, 10], [10, 10, 10]), 0.0)
        self.assertGreater(_visual_difference([0, 0, 0], [255, 255, 255]), 0.9)


def load_transcript_from_payload(segments: list[dict[str, object]]):
    with tempfile.TemporaryDirectory() as temp_dir:
        transcript_path = Path(temp_dir) / "transcript.json"
        transcript_path.write_text(json.dumps({"segments": segments}), encoding="utf-8")
        return load_transcript(transcript_path)


if __name__ == "__main__":
    unittest.main()
