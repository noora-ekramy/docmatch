# Ingestion results

Written by `scripts/eval_ingest.py`. Digital pages are read from the PDF text layer; scanned pages are read with Tesseract after straightening, speck removal and upscaling.

## Test split

| Style | Pages | Read by OCR | Description words | Lines fully read | Amounts exact | Doc number | Total | OCR word error rate | Seconds per page |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 68 | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | n/a | 0.00 |
| noisy | 68 | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | n/a | 0.00 |
| scan | 71 | 71 | 96.6% | 82.1% | 88.2% | 93.9% | 96.4% | 10.1% | 1.38 |
| all | 207 | 71 | 98.8% | 93.7% | 96.2% | 98.0% | 98.8% | 10.1% | 0.46 |

Description words and lines are counted case-insensitively, ignoring punctuation at word edges. Amounts must match exactly, decimal point included. The OCR word error rate compares the scan's text with the text layer of the same document before it was scanned.

## OCR settings compared on the dev scans

| Settings | Description words | Lines fully read | Amounts exact | Word error rate | Seconds per page |
| --- | ---: | ---: | ---: | ---: | ---: |
| render at 300 dpi, no cleanup, mode 6 | 64.0% | 13.2% | 20.1% | 104.0% | 1.57 |
| render at 300 dpi, deskew + median, mode 6 | 65.8% | 12.9% | 29.6% | 100.1% | 2.09 |
| clean at scan dpi, then upscale, mode 6 | 97.0% | 82.4% | 89.8% | 13.4% | 1.51 |
| clean at scan dpi, then upscale, mode 11 | 97.1% | 82.9% | 85.7% | 15.0% | 1.91 |
| clean at scan dpi, then upscale, mode 4 (default) | 97.3% | 84.4% | 90.1% | 10.7% | 1.73 |
| clean at scan dpi, no deskew, mode 4 | 97.2% | 83.1% | 88.2% | 20.9% | 1.63 |

Measured with tesseract 5.5.4 on Darwin arm64.
