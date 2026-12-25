# What each part of the matching adds, test documents

Written by `scripts/eval_ablations.py`, from the lines the model extracted. The first two tables show how often the right catalog item came first, over the 1,860 lines whose product is in the catalog. The last two columns apply the usual approval rules to every line.

## Built up, one part at a time

| | Clean PDFs | Supplier-style PDFs | Scans | All | All, in the top 5 | Lines approved | Approved lines that were right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 on the text as read | 82.7% | 45.9% | 43.1% | 56.6% | 87.1% | 32.4% | 99.8% |
| + fuzzy similarity | 82.7% | 52.8% | 53.0% | 62.4% | 91.2% | 32.4% | 99.8% |
| + abbreviations and typos resolved | 82.7% | 55.0% | 55.9% | 64.1% | 91.8% | 48.3% | 99.7% |
| + pack size | 100.0% | 66.8% | 67.8% | 77.7% | 97.5% | 57.6% | 99.7% |
| + printed SKU, exactly as in the catalog | 100.0% | 70.6% | 70.8% | 80.0% | 97.8% | 60.5% | 99.6% |
| + printed SKU, repaired (whole pipeline) | 100.0% | 81.3% | 81.4% | 87.3% | 98.1% | 68.8% | 99.5% |

## The whole pipeline, with one part taken out

| | Clean PDFs | Supplier-style PDFs | Scans | All | All, in the top 5 | Lines approved | Approved lines that were right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole pipeline | 100.0% | 81.3% | 81.4% | 87.3% | 98.1% | 68.8% | 99.5% |
| without fuzzy similarity | 100.0% | 81.8% | 79.2% | 86.7% | 97.5% | 68.8% | 99.5% |
| without resolving abbreviations and typos | 100.0% | 79.7% | 79.8% | 86.2% | 97.8% | 55.7% | 99.6% |
| without pack size | 100.0% | 75.0% | 74.8% | 82.8% | 94.7% | 66.7% | 99.5% |
| without repairing SKUs | 100.0% | 70.6% | 70.8% | 80.0% | 97.8% | 60.5% | 99.6% |
| without SKUs | 100.0% | 66.8% | 67.8% | 77.7% | 97.5% | 57.6% | 99.7% |

## Checks before a line is approved

| | Approved | Right item and quantity | Wrong item | Wrong quantity |
| --- | ---: | ---: | ---: | ---: |
| Approve every best guess | 99.3% | 79.5% | 381 | 30 |
| Only if the words and the item agree | 70.7% | 98.8% | 0 | 17 |
| Only if the numbers are consistent | 95.8% | 80.6% | 362 | 14 |
| Both (what docmatch does) | 68.8% | 99.5% | 0 | 7 |

Embeddings and a language-model re-ranker were measured on dev, didn't help, and aren't in the pipeline: see [embedding](../embedding/dev.json) and [rerank](../rerank/dev-qwen3.5-9b.json).
