"""Standalone Module 2 subtitle extraction with multi-frame sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

from . import config


class ExtractionError(RuntimeError):
    """Raised when transcript loading, frame extraction, or OCR fails."""


@dataclass(slots=True)
class TranscriptSegment:
    """A Module 1-compatible transcript segment."""

    id: int
    start: float
    end: float
    text: str
    midpoint: float | None = None

    def __post_init__(self) -> None:
        self.start = float(self.start)
        self.end = float(self.end)
        self.text = _normalize_text(self.text)
        if self.midpoint is None:
            self.midpoint = round((self.start + self.end) / 2.0, 3)
        else:
            self.midpoint = float(self.midpoint)

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": self.start,
            "end": self.end,
            "midpoint": self.midpoint,
            "text": self.text,
        }


@dataclass(slots=True)
class SpeechSpan:
    """A merged continuous-dialogue window built from transcript segments."""

    id: int
    segment_ids: list[int]
    start: float
    end: float
    transcript_text: str

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "segment_ids": self.segment_ids,
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "transcript_text": self.transcript_text,
        }


@dataclass(slots=True)
class FrameSample:
    """OCR output for one sampled frame."""

    timestamp: float
    text: str
    confidence: float
    crop_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "text": self.text,
            "confidence": self.confidence,
            "crop_path": self.crop_path,
        }


@dataclass(slots=True)
class SubtitleState:
    """A deduplicated subtitle state discovered across adjacent samples."""

    text: str
    first_seen: float
    last_seen: float
    best_confidence: float
    sample_timestamps: list[float] = field(default_factory=list)
    representative_timestamp: float | None = None
    crop_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "best_confidence": self.best_confidence,
            "sample_timestamps": self.sample_timestamps,
            "representative_timestamp": self.representative_timestamp,
            "crop_path": self.crop_path,
        }


@dataclass(slots=True)
class SpanExtraction:
    """The OCR result for one continuous speech span."""

    span: SpeechSpan
    sample_timestamps: list[float]
    samples: list[FrameSample]
    subtitle_states: list[SubtitleState]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.span.to_dict(),
            "sample_timestamps": self.sample_timestamps,
            "samples": [sample.to_dict() for sample in self.samples],
            "subtitle_states": [state.to_dict() for state in self.subtitle_states],
        }


@dataclass(slots=True)
class SubtitleExtractionResult:
    """Full Module 2 output."""

    source_video: str
    transcript_path: str
    ocr_language: str
    crop_ratio: float
    sample_interval: float
    span_gap_threshold: float
    spans: list[SpanExtraction]
    debug_directory: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_video": self.source_video,
            "transcript_path": self.transcript_path,
            "ocr_language": self.ocr_language,
            "crop_ratio": self.crop_ratio,
            "sample_interval": self.sample_interval,
            "span_gap_threshold": self.span_gap_threshold,
            "debug_directory": self.debug_directory,
            "spans": [span.to_dict() for span in self.spans],
        }


@dataclass(slots=True)
class OcrCandidate:
    """A candidate OCR result from one preprocessing variant."""

    text: str
    confidence: float


def load_transcript(transcript_path: str | Path) -> list[TranscriptSegment]:
    """Load Module 1-compatible transcript JSON."""

    path = Path(transcript_path)
    if not path.exists():
        raise ExtractionError(f"Transcript file does not exist: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"Transcript JSON is invalid: {path}") from exc

    if "segments" not in payload or not isinstance(payload["segments"], list):
        raise ExtractionError("Transcript JSON must contain a top-level 'segments' list.")

    segments: list[TranscriptSegment] = []
    for index, item in enumerate(payload["segments"]):
        try:
            segments.append(
                TranscriptSegment(
                    id=int(item.get("id", index)),
                    start=float(item["start"]),
                    end=float(item["end"]),
                    midpoint=item.get("midpoint"),
                    text=item.get("text", ""),
                )
            )
        except KeyError as exc:
            raise ExtractionError(
                f"Transcript segment is missing required field: {exc}"
            ) from exc

    return segments


def merge_transcript_segments(
    segments: list[TranscriptSegment],
    max_gap: float = config.DEFAULT_SPAN_GAP_THRESHOLD_SECONDS,
) -> list[SpeechSpan]:
    """Merge small-gap segments into continuous-dialogue spans."""

    if not segments:
        return []

    ordered = sorted(segments, key=lambda segment: (segment.start, segment.end))
    spans: list[SpeechSpan] = []

    current_ids = [ordered[0].id]
    current_start = ordered[0].start
    current_end = ordered[0].end
    current_text_parts = [ordered[0].text]

    for segment in ordered[1:]:
        gap = segment.start - current_end
        # Small silence gaps usually mean the on-screen subtitle flow is still continuous.
        if gap <= max_gap:
            current_ids.append(segment.id)
            current_end = max(current_end, segment.end)
            current_text_parts.append(segment.text)
            continue

        spans.append(
            SpeechSpan(
                id=len(spans),
                segment_ids=current_ids.copy(),
                start=current_start,
                end=current_end,
                transcript_text=_normalize_text(" ".join(current_text_parts)),
            )
        )
        current_ids = [segment.id]
        current_start = segment.start
        current_end = segment.end
        current_text_parts = [segment.text]

    spans.append(
        SpeechSpan(
            id=len(spans),
            segment_ids=current_ids.copy(),
            start=current_start,
            end=current_end,
            transcript_text=_normalize_text(" ".join(current_text_parts)),
        )
    )
    return spans


def compute_sample_timestamps(
    start: float,
    end: float,
    sample_interval: float = config.DEFAULT_SAMPLE_INTERVAL_SECONDS,
    edge_margin: float = config.DEFAULT_EDGE_MARGIN_SECONDS,
) -> list[float]:
    """Compute multiple safe sample timestamps across a span."""

    duration = max(0.0, end - start)
    if duration <= 0:
        return [round(start, 3)]

    if duration <= sample_interval:
        return [round((start + end) / 2.0, 3)]

    safe_margin = min(edge_margin, duration / 4.0)
    safe_start = start + safe_margin
    safe_end = end - safe_margin

    if safe_start >= safe_end:
        return [round((start + end) / 2.0, 3)]

    timestamps: list[float] = []
    current = safe_start
    while current <= safe_end + 1e-9:
        timestamps.append(round(current, 3))
        current += sample_interval

    midpoint = round((start + end) / 2.0, 3)
    # Keep one central sample even when the interval grid lands around it.
    if all(abs(timestamp - midpoint) > sample_interval / 3.0 for timestamp in timestamps):
        timestamps.append(midpoint)

    return sorted(set(timestamps))


def crop_subtitle_region(frame: Any, crop_ratio: float) -> Any:
    """Crop the bottom subtitle band from a frame."""

    if not 0 < crop_ratio < 1:
        raise ExtractionError("crop_ratio must be between 0 and 1.")

    frame_height = frame.shape[0]
    start_y = max(0, int(frame_height * (1.0 - crop_ratio)))
    return frame[start_y:, :]


def collapse_samples_into_states(
    samples: list[FrameSample],
    similarity_threshold: float = config.DEFAULT_TEXT_SIMILARITY_THRESHOLD,
) -> list[SubtitleState]:
    """Merge repeated OCR results while preserving changes in subtitle text."""

    states: list[SubtitleState] = []

    for sample in samples:
        normalized = _normalize_text(sample.text)
        if not _comparison_text(normalized):
            continue

        # OCR on adjacent frames is noisy, so compare against a cleaned text form.
        if states and _texts_match(states[-1].text, normalized, similarity_threshold):
            states[-1].last_seen = sample.timestamp
            states[-1].sample_timestamps.append(sample.timestamp)
            if _should_replace_state_representative(states[-1], sample):
                states[-1].text = normalized
                states[-1].best_confidence = sample.confidence
                states[-1].representative_timestamp = sample.timestamp
            else:
                states[-1].best_confidence = max(states[-1].best_confidence, sample.confidence)
            continue

        states.append(
            SubtitleState(
                text=normalized,
                first_seen=sample.timestamp,
                last_seen=sample.timestamp,
                best_confidence=sample.confidence,
                sample_timestamps=[sample.timestamp],
                representative_timestamp=sample.timestamp,
            )
        )

    return states


def extract_subtitles(
    video_path: str | Path,
    transcript_path: str | Path,
    output_dir: str | Path | None = None,
    crop_ratio: float = config.DEFAULT_SUBTITLE_CROP_RATIO,
    ocr_language: str = config.DEFAULT_OCR_LANGUAGE,
    max_gap: float = config.DEFAULT_SPAN_GAP_THRESHOLD_SECONDS,
    sample_interval: float = config.DEFAULT_SAMPLE_INTERVAL_SECONDS,
    edge_margin: float = config.DEFAULT_EDGE_MARGIN_SECONDS,
    visual_change_threshold: float = config.DEFAULT_VISUAL_CHANGE_THRESHOLD,
    save_debug_crops: bool = True,
) -> SubtitleExtractionResult:
    """Run standalone Module 2 subtitle extraction."""

    video_file = Path(video_path)
    if not video_file.exists():
        raise ExtractionError(f"Video file does not exist: {video_file}")

    target_dir = Path(output_dir) if output_dir is not None else config.DEFAULT_OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = target_dir / config.DEFAULT_DEBUG_DIRNAME if save_debug_crops else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    segments = load_transcript(transcript_path)
    spans = merge_transcript_segments(segments, max_gap=max_gap)

    cv2 = _import_cv2()
    pytesseract = _import_pytesseract()
    capture = cv2.VideoCapture(str(video_file))
    if not capture.isOpened():
        raise ExtractionError(f"Could not open video file: {video_file}")

    extracted_spans: list[SpanExtraction] = []
    try:
        for span in spans:
            candidate_timestamps = compute_sample_timestamps(
                span.start,
                span.end,
                sample_interval=sample_interval,
                edge_margin=edge_margin,
            )
            samples: list[FrameSample] = []
            accepted_crops: list[Any] = []
            last_signature: list[int] | None = None

            for timestamp in candidate_timestamps:
                frame = _read_frame_at_timestamp(capture, timestamp, cv2)
                cropped = crop_subtitle_region(frame, crop_ratio)
                signature = _build_visual_signature(cropped, cv2)
                if last_signature is not None:
                    difference = _visual_difference(last_signature, signature)
                    # Skip near-identical crops so one long subtitle does not generate redundant OCR work.
                    if difference < visual_change_threshold:
                        continue

                variants = _prepare_ocr_variants(cropped, cv2)
                best_candidate = choose_best_ocr_candidate(
                    variants=variants,
                    ocr_language=ocr_language,
                    pytesseract_module=pytesseract,
                )

                samples.append(
                    FrameSample(
                        timestamp=timestamp,
                        text=best_candidate.text,
                        confidence=best_candidate.confidence,
                    )
                )
                accepted_crops.append(cropped)
                last_signature = signature

            # Always keep at least one sample so short spans still produce output.
            if not samples and candidate_timestamps:
                timestamp = candidate_timestamps[0]
                frame = _read_frame_at_timestamp(capture, timestamp, cv2)
                cropped = crop_subtitle_region(frame, crop_ratio)
                variants = _prepare_ocr_variants(cropped, cv2)
                best_candidate = choose_best_ocr_candidate(
                    variants=variants,
                    ocr_language=ocr_language,
                    pytesseract_module=pytesseract,
                )
                samples.append(
                    FrameSample(
                        timestamp=timestamp,
                        text=best_candidate.text,
                        confidence=best_candidate.confidence,
                    )
                )
                accepted_crops.append(cropped)

            subtitle_states = collapse_samples_into_states(samples)
            if debug_dir is not None:
                # Save one representative crop per final subtitle state instead of every raw sample.
                _save_representative_crops(
                    span_id=span.id,
                    samples=samples,
                    crops=accepted_crops,
                    subtitle_states=subtitle_states,
                    debug_dir=debug_dir,
                    cv2=cv2,
                )
            extracted_spans.append(
                SpanExtraction(
                    span=span,
                    sample_timestamps=[sample.timestamp for sample in samples],
                    samples=samples,
                    subtitle_states=subtitle_states,
                )
            )
    finally:
        capture.release()

    result = SubtitleExtractionResult(
        source_video=str(video_file),
        transcript_path=str(Path(transcript_path)),
        ocr_language=ocr_language,
        crop_ratio=crop_ratio,
        sample_interval=sample_interval,
        span_gap_threshold=max_gap,
        spans=extracted_spans,
        debug_directory=str(debug_dir) if debug_dir is not None else None,
    )
    write_extraction_artifacts(result, target_dir)
    return result


def write_extraction_artifacts(
    result: SubtitleExtractionResult,
    output_dir: str | Path,
) -> Path:
    """Write canonical JSON output for Module 3."""

    output_path = Path(output_dir) / config.DEFAULT_RESULT_FILENAME
    output_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def choose_best_ocr_candidate(
    variants: dict[str, Any],
    ocr_language: str,
    pytesseract_module: Any,
) -> OcrCandidate:
    """Run OCR on multiple variants and keep the best-scoring result."""

    best = OcrCandidate(text="", confidence=0.0)
    best_score = float("-inf")

    for _name, image in variants.items():
        candidate = _run_tesseract(image, ocr_language, pytesseract_module)
        # Confidence is primary, but slightly reward longer non-empty OCR results.
        score = candidate.confidence + (len(candidate.text) * 0.25)
        if score > best_score:
            best = candidate
            best_score = score

    return best


def _run_tesseract(image: Any, ocr_language: str, pytesseract_module: Any) -> OcrCandidate:
    """Extract text and confidence from a preprocessed image."""

    try:
        data = pytesseract_module.image_to_data(
            image,
            lang=ocr_language,
            config="--psm 6",
            output_type=pytesseract_module.Output.DICT,
        )
    except pytesseract_module.pytesseract.TesseractNotFoundError as exc:
        raise ExtractionError(
            "Tesseract OCR is not installed or not available on PATH. "
            "Install the system `tesseract-ocr` package and rerun."
        ) from exc
    except pytesseract_module.pytesseract.TesseractError as exc:
        raise ExtractionError(f"Tesseract OCR failed: {exc}") from exc

    words: list[str] = []
    confidences: list[float] = []
    for text, confidence in zip(data.get("text", []), data.get("conf", [])):
        normalized = _normalize_text(text)
        if not normalized:
            continue
        try:
            numeric_confidence = float(confidence)
        except (TypeError, ValueError):
            numeric_confidence = -1.0
        if numeric_confidence < 0:
            continue

        words.append(normalized)
        confidences.append(numeric_confidence)

    if words:
        average_confidence = round(sum(confidences) / len(confidences), 2)
        return OcrCandidate(text=_normalize_text(" ".join(words)), confidence=average_confidence)

    try:
        fallback_text = _normalize_text(
            pytesseract_module.image_to_string(image, lang=ocr_language, config="--psm 6")
        )
    except pytesseract_module.pytesseract.TesseractNotFoundError as exc:
        raise ExtractionError(
            "Tesseract OCR is not installed or not available on PATH. "
            "Install the system `tesseract-ocr` package and rerun."
        ) from exc
    except pytesseract_module.pytesseract.TesseractError as exc:
        raise ExtractionError(f"Tesseract OCR failed: {exc}") from exc

    return OcrCandidate(text=fallback_text, confidence=0.0 if fallback_text else 0.0)


def _prepare_ocr_variants(cropped: Any, cv2: Any) -> dict[str, Any]:
    """Create OCR-friendly variants of a cropped subtitle region."""

    grayscale = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(grayscale, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(upscaled, (3, 3), 0)
    _threshold, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    return {
        "gray": upscaled,
        "otsu": otsu,
        "adaptive": adaptive,
    }


def _read_frame_at_timestamp(capture: Any, timestamp: float, cv2: Any) -> Any:
    """Seek to a timestamp and read a frame."""

    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
    success, frame = capture.read()
    if not success or frame is None:
        raise ExtractionError(f"Could not read frame at timestamp {timestamp:.3f}s")
    return frame


def _texts_match(left: str, right: str, threshold: float) -> bool:
    """Treat highly similar OCR strings as the same subtitle state."""

    left_norm = _comparison_text(left)
    right_norm = _comparison_text(right)
    if not left_norm or not right_norm:
        return False
    if left_norm == right_norm:
        return True
    left_tokens = set(left_norm.split())
    right_tokens = set(right_norm.split())
    if left_tokens and right_tokens:
        overlap = len(left_tokens & right_tokens) / max(1, min(len(left_tokens), len(right_tokens)))
        if overlap >= 0.75:
            return True
    return SequenceMatcher(a=left_norm, b=right_norm).ratio() >= threshold


def _normalize_text(text: Any) -> str:
    """Collapse OCR whitespace without stripping script characters."""

    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = re.sub(r"<[^>]+>", " ", normalized)
    normalized = normalized.replace("♪", " ")
    normalized = normalized.replace("“", "\"").replace("”", "\"")
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = normalized.replace("—", "-").replace("–", "-")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _comparison_text(text: Any) -> str:
    """Build a comparison-friendly OCR string for deduplication."""

    normalized = _normalize_text(text).lower()
    normalized = re.sub(r"[_|/\\\\~`=]+", " ", normalized)
    # Drop leading and decorative OCR junk before comparing neighboring samples.
    normalized = re.sub(r"^[^\w\u0900-\u097F\u0C80-\u0CFF]+", "", normalized)
    normalized = re.sub(r"[^\w\u0900-\u097F\u0C80-\u0CFF!?.,:'\"()\- ]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _should_replace_state_representative(state: SubtitleState, sample: FrameSample) -> bool:
    """Prefer clearer, higher-confidence samples as the state representative."""

    if sample.confidence > state.best_confidence:
        return True
    return (
        sample.confidence == state.best_confidence
        and len(_comparison_text(sample.text)) > len(_comparison_text(state.text))
    )


def _build_visual_signature(cropped: Any, cv2: Any) -> list[int]:
    """Create a compact visual signature for detecting near-identical crops."""

    # A tiny grayscale thumbnail is enough to detect repeated subtitle bands cheaply.
    grayscale = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    thumbnail = cv2.resize(grayscale, (32, 12), interpolation=cv2.INTER_AREA)
    return [int(value) for value in thumbnail.flatten().tolist()]


def _visual_difference(left: list[int], right: list[int]) -> float:
    """Return normalized mean absolute pixel difference between signatures."""

    if len(left) != len(right) or not left:
        return 1.0
    total = sum(abs(l_value - r_value) for l_value, r_value in zip(left, right))
    return total / (len(left) * 255.0)


def _save_representative_crops(
    span_id: int,
    samples: list[FrameSample],
    crops: list[Any],
    subtitle_states: list[SubtitleState],
    debug_dir: Path,
    cv2: Any,
) -> None:
    """Save one crop image per deduplicated subtitle state."""

    samples_by_timestamp = {
        sample.timestamp: (sample, crops[index])
        for index, sample in enumerate(samples)
    }

    for state_index, state in enumerate(subtitle_states):
        if state.representative_timestamp is None:
            continue
        sample_and_crop = samples_by_timestamp.get(state.representative_timestamp)
        if sample_and_crop is None:
            continue

        sample, crop = sample_and_crop
        crop_path = debug_dir / (
            f"span_{span_id:02d}_state_{state_index:02d}_{state.representative_timestamp:06.3f}.png"
        )
        cv2.imwrite(str(crop_path), crop)
        sample.crop_path = str(crop_path)
        state.crop_path = str(crop_path)


def _import_cv2() -> Any:
    """Lazily import OpenCV for easier testability."""

    try:
        import cv2
    except ImportError as exc:
        raise ExtractionError(
            "opencv-python is not installed. Run `pip install -r requirements.txt`."
        ) from exc
    return cv2


def _import_pytesseract() -> Any:
    """Lazily import pytesseract for easier testability."""

    try:
        import pytesseract
    except ImportError as exc:
        raise ExtractionError(
            "pytesseract is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    try:
        pytesseract.get_tesseract_version()
    except pytesseract.pytesseract.TesseractNotFoundError as exc:
        raise ExtractionError(
            "Tesseract OCR is not installed or not available on PATH. "
            "Install the system `tesseract-ocr` package and rerun."
        ) from exc

    return pytesseract
