# Pipeline results: qwen3.5-9b, test documents

Written by `scripts/eval_pipeline.py`, scored with [evalwatch](https://github.com/noora-ekramy/evalwatch). Everything starts from the PDF, so mistakes in reading count against the later steps too.

|  | Clean PDFs | Supplier-style PDFs | Scans | All |
| --- | ---: | ---: | ---: | ---: |
| Documents | 66 | 66 | 66 | 198 |
| Lines | 637 | 675 | 706 | 2018 |
| Extraction F1, line fields | 100.0% | 99.0% | 86.1% | 94.9% |
| Right catalog item first | 100.0% | 81.3% | 81.4% | 87.3% |
| Right catalog item in the top 5 | 100.0% | 98.7% | 95.9% | 98.1% |
| Lines approved without a person | 92.5% | 64.6% | 51.6% | 68.8% |
| Approved lines that were right | 100.0% | 100.0% | 98.1% | 99.5% |
| Documents with every line approved | 51.5% | 7.6% | 1.5% | 20.2% |
| Input tokens per document | 958 | 961 | 993 | 971 |
| Output tokens per document | 915 | 938 | 962 | 939 |
| Median seconds per document | 52.2 | 41.6 | 25.1 | 41.0 |
| Seconds per line | 5.7 | 5.1 | 5.1 | 5.3 |

## Reading the table

- Lines are the ones printed on the documents, plus any the model invented. A line the model missed counts as not matched and not approved. (`results/decisions` leaves missed lines out, so its approved share is slightly higher.)
- *Right catalog item* covers the lines whose product is in the catalog.
- *Approved lines that were right* needs both the item and the quantity to be right. Over all documents the 95% interval is 99.0% to 99.8%.
- The model runs locally, so there is no API cost. The token counts are there to work out what a hosted model would cost.
- Speed is from 15 of the test documents, picked at random and read one at a time on a MacBook Pro (M1 Pro, 16 GB) (`scripts/eval_speed.py`). Accuracy is from all of them.

The per-case scores are in `documents.scores.json` and `lines.scores.json`. CI runs `scripts/eval_pipeline.py --check`, which scores the current code on the saved extractions and fails if a case that was right is now wrong.
