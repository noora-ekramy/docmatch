# What each part of the matching adds, dev documents

Written by `scripts/eval_ablations.py`, from the lines the model extracted. The first two tables show how often the right catalog item came first, over the 191 lines whose product is in the catalog. The last two columns apply the usual approval rules to every line.

## Built up, one part at a time

| | Clean PDFs | Supplier-style PDFs | Scans | All | All, in the top 5 | Lines approved | Approved lines that were right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 on the text as read | 85.2% | 55.3% | 44.4% | 64.4% | 93.7% | 43.8% | 100.0% |
| + fuzzy similarity | 85.2% | 66.0% | 50.8% | 69.1% | 94.8% | 43.8% | 100.0% |
| + abbreviations and typos resolved | 85.2% | 66.0% | 50.8% | 69.1% | 94.8% | 54.4% | 100.0% |
| + pack size | 100.0% | 74.5% | 68.3% | 83.2% | 99.0% | 65.0% | 100.0% |
| + printed SKU, exactly as in the catalog | 100.0% | 76.6% | 73.0% | 85.3% | 99.0% | 66.4% | 100.0% |
| + printed SKU, repaired (whole pipeline) | 100.0% | 83.0% | 84.1% | 90.6% | 99.0% | 72.4% | 100.0% |

## The whole pipeline, with one part taken out

| | Clean PDFs | Supplier-style PDFs | Scans | All | All, in the top 5 | Lines approved | Approved lines that were right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole pipeline | 100.0% | 83.0% | 84.1% | 90.6% | 99.0% | 72.4% | 100.0% |
| without fuzzy similarity | 100.0% | 83.0% | 85.7% | 91.1% | 100.0% | 72.4% | 100.0% |
| without resolving abbreviations and typos | 100.0% | 85.1% | 84.1% | 91.1% | 98.4% | 66.8% | 100.0% |
| without pack size | 100.0% | 74.5% | 74.6% | 85.3% | 95.8% | 68.7% | 100.0% |
| without repairing SKUs | 100.0% | 76.6% | 73.0% | 85.3% | 99.0% | 66.4% | 100.0% |
| without SKUs | 100.0% | 74.5% | 68.3% | 83.2% | 99.0% | 65.0% | 100.0% |

## Checks before a line is approved

| | Approved | Right item and quantity | Wrong item | Wrong quantity |
| --- | ---: | ---: | ---: | ---: |
| Approve every best guess | 100.0% | 78.8% | 44 | 2 |
| Only if the words and the item agree | 73.3% | 98.7% | 0 | 2 |
| Only if the numbers are consistent | 98.6% | 79.9% | 43 | 0 |
| Both (what docmatch does) | 72.4% | 100.0% | 0 | 0 |

Embeddings and a language-model re-ranker were measured on dev, didn't help, and aren't in the pipeline: see [embedding](../embedding/dev.json) and [rerank](../rerank/dev-qwen3.5-9b.json).
