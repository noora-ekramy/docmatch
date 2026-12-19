# Extraction results: qwen3.5-9b, test split

Written by `scripts/eval_extract.py`. Each document is read by `docmatch.ingest` (Tesseract for scans) and its text is sent to the model with a JSON Schema.

| Style | Documents | Line-field F1 | Lines found (F1) | Lines fully right | Header fields right | Documents fully right | Failed | Seconds per document |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 66 | 100.0% | 100.0% | 99.7% | 98.5% | 89.4% | 0 | 79.1 |
| noisy | 66 | 99.0% | 99.6% | 96.1% | 97.4% | 71.2% | 0 | 82.1 |
| scan | 66 | 86.1% | 98.9% | 48.4% | 92.7% | 1.5% | 0 | 85.6 |
| all | 198 | 94.9% | 99.5% | 80.6% | 96.2% | 54.0% | 0 | 82.3 |

## Line fields, all styles

| Field | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| description | 89.0% | 88.7% | 88.9% |
| code | 93.5% | 94.5% | 94.0% |
| quantity | 97.0% | 96.7% | 96.8% |
| unit | 97.7% | 97.4% | 97.5% |
| unit_price | 95.8% | 96.0% | 95.9% |
| amount | 96.5% | 96.8% | 96.6% |

## Header fields, share right

| Field | clean | noisy | scan | all |
| --- | ---: | ---: | ---: | ---: |
| kind | 100.0% | 100.0% | 100.0% | 100.0% |
| number | 100.0% | 100.0% | 95.5% | 98.5% |
| date | 100.0% | 98.5% | 98.5% | 99.0% |
| currency | 100.0% | 100.0% | 97.0% | 99.0% |
| seller | 92.4% | 87.9% | 86.4% | 88.9% |
| buyer | 92.4% | 87.9% | 81.8% | 87.4% |
| subtotal | 100.0% | 100.0% | 86.4% | 95.5% |
| tax_rate | 100.0% | 100.0% | 89.4% | 96.5% |
| tax | 100.0% | 100.0% | 93.9% | 98.0% |
| total | 100.0% | 100.0% | 98.5% | 99.5% |

## Arithmetic checks

After extraction, docmatch checks the numbers against each other (quantity x price = amount, lines add up to the subtotal, subtotal + tax = total, rate x subtotal = tax).

| Style | Documents flagged | Documents with a mistake that were flagged | Flagged documents that had a mistake |
| --- | ---: | ---: | ---: |
| clean | 0 | 0.0% | n/a |
| noisy | 2 | 10.5% | 100.0% |
| scan | 44 | 67.7% | 100.0% |
| all | 46 | 50.5% | 100.0% |

## Prompt versions compared on dev

Prompts were changed only on dev documents, never on test. Version 2 added the note on OCR digit misreads (`$` or `§` for 5) and that codes contain digits; after it, a code with no digits is moved back into the description in code.

| Prompt | Dev documents | Line-field F1, all | Line-field F1, scans | Lines fully right, scans |
| --- | ---: | ---: | ---: | ---: |
| v1 | 15 | 95.9% | 88.0% | 54.8% |
| v2 | 15 | 96.5% | 89.5% | 58.9% |

## How it is scored

Predicted lines are paired with true lines by an order-preserving alignment on description similarity. Line-field F1 counts each value (description, code, quantity, unit, unit price, amount): right values are true positives, wrong or invented ones false positives, missed or wrong ones false negatives. Text is compared ignoring case and repeated spaces, numbers to within half a cent. The ground-truth description is the text as printed before any OCR, so on scans an OCR misread the model copies counts as wrong.

Model `qwen3.5-9b`, temperature 0, through llama.cpp llama-server on Darwin arm64. Input 971 and output 939 tokens per document on average; model time p50 71.5 s, p95 174.8 s, with 3 documents at a time on a laptop that was also in use, so one document on an idle machine is faster. Cost: $0, running locally.
