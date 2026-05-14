# Burn-in Subtitle Checker

This repository contains a standalone implementation of **Goal 2: Subtitle Extraction** for the DMP 2026 issue.

The module reads a saved `transcript.json` from Module 1, opens the source video, samples multiple frames across continuous dialogue spans, crops the subtitle band, runs OCR with Tesseract, and writes structured subtitle observations for downstream mismatch detection.

## Overall Project Architecture

The full project described in the DMP issue can be seen as a three-module pipeline:

1. **Module 1 - Audio Transcription**
   Extract audio from video and generate timestamped speech segments.
2. **Module 2 - Subtitle Extraction**
   Use segment timing as guidance to sample subtitle frames and recover on-screen subtitle text with OCR.
3. **Module 3 - Mismatch Detection and Report**
   Compare spoken text against subtitle text and generate a human-reviewable mismatch report.

```mermaid
flowchart LR
    A[Input Video] --> B[Module 1: Audio Transcription]
    B --> C[transcript.json]
    A --> D[Module 2: Subtitle Extraction]
    C --> D
    D --> E[ocr_segments.json]
    C --> F[Module 3: Mismatch Detection]
    E --> F
    F --> G[HTML or JSON Review Report]
```

## Module 2 Architecture

This implementation keeps Module 2 independent at runtime while still respecting the full-project contract. Instead of rerunning Whisper inside Module 2, it consumes a saved `transcript.json` and uses those timestamps as a timing scaffold.

```mermaid
flowchart TD
    A[Video File] --> B[Transcript Loader]
    C[transcript.json] --> B
    B --> D[Merge Near-Continuous Segments]
    D --> E[Speech Spans]
    E --> F[Multi-Frame Timestamp Sampler]
    F --> G[Read Frame at Timestamp]
    G --> H[Crop Bottom 15 Percent]
    H --> I[Preprocess Variants]
    I --> J[Tesseract OCR]
    J --> K[Choose Best OCR Candidate]
    K --> L[Visual and Text Deduplication]
    L --> M[Subtitle States]
    M --> N[ocr_segments.json]
```

## Module 2 Detailed Flow

This is the exact design idea behind the implementation:

- load transcript segments using the Module 1 schema
- merge adjacent segments when the silence gap is small enough to treat them as one continuous dialogue span
- generate multiple candidate sample timestamps across each span, not just one midpoint
- skip near-identical crops so the accepted samples are more visually distinct
- OCR each accepted crop using several preprocessing variants
- keep the strongest OCR candidate for that accepted sample
- collapse noisy repeated OCR outputs into a smaller set of subtitle states
- optionally save one representative crop image per subtitle state

That means the module is no longer doing:

- one audio segment -> one midpoint frame -> one OCR result

Instead, it is doing:

- one continuous speech span -> multiple distinct frame checks -> deduplicated subtitle states

## Why This Module 2 Is Stronger Than Midpoint-Only OCR

The issue describes a baseline approach of taking the midpoint frame of each audio segment and cropping the bottom 15% for OCR.

That is a useful starting point, but it can miss real subtitle changes because:

- long spoken segments may span multiple subtitle cues
- subtitle text may update before or after the ASR segment midpoint
- subtitle editors often split continuous speech into cleaner on-screen chunks

This implementation keeps the same spirit as the issue, but improves robustness by:

- reading Module 1 timestamps from `transcript.json`
- merging near-continuous ASR segments into a single speech span
- sampling multiple frames across that span instead of just one midpoint
- deduplicating repeated OCR output and preserving subtitle changes inside the same spoken stretch
- skipping near-identical subtitle crops to reduce redundant OCR work and repetitive debug images

## Why This Goal 2 Submission Stands Out

The strongest part of this submission is not just that it performs OCR, but that it models how subtitles are actually authored in edited video.

Compared to a more literal midpoint-only implementation, this version is stronger because it:

- treats transcript timing as guidance, not as a rigid subtitle boundary
- handles continuous dialogue where subtitles may refresh mid-sentence
- tries to keep sampled frames visually distinct instead of blindly OCRing every near-identical subtitle frame
- separates raw OCR evidence from deduplicated subtitle states
- produces cleaner debug output by saving representative crops per subtitle state
- stays modular by accepting `transcript.json` directly, which makes review easier and keeps Module 2 independently runnable

## What This PR Implements

- standalone Module 2 CLI
- transcript JSON loading using the Module 1 segment schema
- continuous-dialogue span detection based on small silence gaps
- multi-frame subtitle sampling across each span
- subtitle-region crop using the bottom 15% of the frame
- OCR preprocessing variants for better subtitle readability
- Tesseract OCR with confidence-based variant selection
- structured JSON output with per-sample OCR data and deduplicated subtitle states
- optional debug crop images for inspection
- unit tests for span merging, timestamp sampling, OCR deduplication, and transcript loading

## Project Layout

```text
.
├── demo_assets/
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   └── subtitle_extractor.py
└── tests/
    └── test_subtitle_extractor.py
```

## Prerequisites

- Python 3.10+
- system `tesseract` installed and available on `PATH`

Check `tesseract` locally:

```bash
tesseract --version
```

Install the relevant language packs for your content. For example, Hindi and Kannada typically require system packages for `hin` and `kan`.

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Input Contract

This module intentionally works independently of live Module 1 execution.

It expects:

1. a source video
2. a saved `transcript.json` with a Module 1-style schema

Example segment shape:

```json
{
  "id": 0,
  "start": 0.0,
  "end": 1.8,
  "midpoint": 0.9,
  "text": "hello there"
}
```

## Run Module 2

Run the bundled synthetic demo:

```bash
python -m src.cli extract-subtitles \
  --video demo_assets/sample_subtitles.mp4 \
  --transcript demo_assets/sample_transcript.json \
  --output-dir outputs/module2 \
  --ocr-language eng
```

Run on your own file:

```bash
python -m src.cli extract-subtitles \
  --video /path/to/video.mp4 \
  --transcript /path/to/transcript.json \
  --output-dir outputs/module2 \
  --ocr-language hin+kan+eng
```

## Output Files

The output directory contains:

- `ocr_segments.json`: canonical machine-readable OCR output for Module 3
- `debug_crops/`: optional cropped subtitle images captured at sample timestamps

The JSON includes:

- transcript span metadata
- sample timestamps used inside each span
- OCR text and confidence per sampled frame
- deduplicated subtitle states discovered across the span

## Tests

Run the unit tests:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

The tests are fast and offline. They mock OCR-related behavior where needed, so they do not require OpenCV or Tesseract just to validate the core sampling and grouping logic.

## Stop Behavior

The CLI is a one-shot command and exits after extraction finishes.

If you need to stop it early:

```text
Ctrl+C
```

There is no background service in this PR.

## Notes On Accuracy

- midpoint-only OCR is brittle for long or continuous dialogue
- multi-frame sampling is better at catching subtitle refreshes within the same spoken stretch
- OCR quality still depends heavily on subtitle contrast, font style, compression, and installed language packs
- for Indic content, use explicit Tesseract languages such as `hin`, `kan`, or combined values like `hin+kan+eng`
