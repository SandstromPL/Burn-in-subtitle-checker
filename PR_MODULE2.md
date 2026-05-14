# PR Title

`feat(module-2): multi-frame burned-in subtitle extraction with span-aware OCR deduplication`

# PR Body

## Summary

This PR implements **Goal 2 - Subtitle Extraction** for the DMP 2026 Burn-in Subtitle Checker project.

The baseline problem statement suggests capturing the midpoint frame of each audio segment, cropping the bottom 15% subtitle region, and running OCR on that crop. This PR keeps that spirit, but improves the approach for real edited video where subtitle cues do not always align cleanly with ASR segment boundaries.

Instead of treating each transcript segment as exactly one subtitle frame, this implementation:

- reads a saved `transcript.json` produced by Module 1
- merges near-continuous transcript segments into a single speech span
- samples **multiple frames** across that span instead of relying only on one midpoint
- filters out near-identical subtitle crops to reduce repetitive OCR work
- applies OCR preprocessing variants and chooses the strongest OCR candidate
- collapses noisy repeated OCR outputs into a smaller set of subtitle states
- writes a structured `ocr_segments.json` output for Module 3

## Why this Goal 2 approach is stronger

This module is designed around the practical reality of subtitle authoring:

- a long spoken stretch can contain multiple subtitle refreshes
- subtitle text can change before or after an ASR midpoint
- repeated OCR on near-identical frames creates noisy output and redundant debug crops

So the improvement here is not just "more frames"; it is:

**continuous speech span -> multiple distinct frame samples -> deduplicated subtitle states**

That makes the output more useful for downstream mismatch detection and closer to real subtitle timing behavior than a strict midpoint-only baseline.

## What this PR includes

- standalone Module 2 CLI:
  - `python -m src.cli extract-subtitles --video ... --transcript ...`
- transcript loading using the Module 1 JSON contract
- near-continuous segment merging into speech spans
- multi-frame subtitle sampling across each span
- bottom 15% subtitle-band crop
- OCR preprocessing variants:
  - grayscale upscaling
  - Otsu thresholding
  - adaptive thresholding
- Tesseract OCR with confidence-based candidate selection
- visual deduplication to skip near-identical crops
- OCR text normalization and subtitle-state deduplication
- representative debug crop saving per subtitle state
- structured `ocr_segments.json` output
- unit tests for:
  - transcript loading
  - span merging
  - timestamp sampling
  - OCR deduplication
  - language propagation
  - utility behavior

## Architecture

### Overall project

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

### Module 2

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

## Demo assets

This PR includes lightweight demo assets:

- `demo_assets/sample_subtitles.mp4`
- `demo_assets/sample_transcript.json`

I also validated the approach on a real short-film case using a subtitle file adapted into Module 1-style transcript JSON to stress-test long-form behavior and repetitive subtitle spans.

## How to run

```bash
python -m src.cli extract-subtitles \
  --video demo_assets/sample_subtitles.mp4 \
  --transcript demo_assets/sample_transcript.json \
  --output-dir outputs/module2 \
  --ocr-language eng
```

## Notes / limitations

- OCR quality still depends on subtitle contrast, font style, compression, and installed Tesseract language packs
- Indic-language OCR support depends on system-installed Tesseract languages such as `hin` and `kan`
- This module currently focuses on robust subtitle extraction and state recovery; mismatch scoring is intentionally left for Module 3

## Validation

- `python -m unittest discover -s tests -p "test_*.py"`
- `python -m compileall -q src tests`

