# docmatch

Extract line items from messy PDFs and scans, match them to a product catalog, and send low-confidence cases to human review.

![Reviewing the lines docmatch was not sure about](docs/review-demo.gif)

## Results

On 198 synthetic test documents, starting from the PDF, with a free 9B model running on a laptop:

| | Clean PDFs | Supplier-style PDFs | Scans | All |
| --- | ---: | ---: | ---: | ---: |
| Extraction F1, line fields | 100.0% | 99.0% | 86.1% | 94.9% |
| Right catalog item first | 100.0% | 81.3% | 81.4% | 87.3% |
| Lines approved without a person | 92.5% | 64.6% | 51.6% | 68.8% |
| Approved lines that were right | 100.0% | 100.0% | 98.1% | 99.5% |

The other lines go to a person, with the closest items to pick from. When the product is in the catalog, the right item is among the first five for 98.1% of lines. The API cost is $0, because the model runs locally: about 970 tokens in and 940 out per document. A typical document takes 41 seconds on an M1 Pro laptop, nearly all of it the model writing its answer (15 documents, one at a time).

These are generated documents and a tidy catalog, so expect lower numbers on real ones. [Full results](results/pipeline/README.md), scored case by case with [evalwatch](https://github.com/noora-ekramy/evalwatch). CI scores every change on the same saved extractions and fails if a line or document that was right is now wrong.

## Try it

Needs [uv](https://docs.astral.sh/uv/) and nothing else: no model, no API key. The demo fills the review page with 217 lines the model has already read.

```bash
git clone https://github.com/noora-ekramy/docmatch
cd docmatch
uv sync
uv run python scripts/demo_review.py
uv run docmatch review --catalog data/catalog.csv --queue demo-review.db
```

157 lines are already approved. The other 60 are waiting on the page that opens at http://127.0.0.1:8765. Press a number to pick an item, `N` if it isn't in the catalog, `U` to undo.

## How it works

```mermaid
flowchart TD
    A[PDF or scan] --> B[Read the text<br>OCR if it is a scan]
    B --> C[Extract header and lines<br>local language model]
    C --> D[Standard form<br>units, numbers, SKUs, abbreviations]
    D --> E[Find the catalog item<br>SKU, BM25 and fuzzy search]
    E --> F{Do the line and the item<br>explain each other?}
    F -->|yes, 68.8% of lines| G[Approved]
    F -->|no| H[A person decides<br>on the review page]
    G --> I[CSV export]
    H --> I
```

The language model only reads. It never chooses the catalog item and never approves anything: plain rules do that, and give a reason for every line they refuse, such as *The line doesn't say which brand: Orvane, Teskel.* Embeddings and a language-model re-ranker were built and measured too, and left out because they didn't help.

- [Case study](docs/case-study.md): one scanned purchase request, seven lines, what was approved and why
- [How it works, step by step](docs/how-it-works.md): each step with its own measurements
- [What each part of the matching adds](results/ablations/test.md)

## Use it on your own documents

You need a catalog as CSV with the same columns as [data/catalog.csv](data/catalog.csv), and an OpenAI-compatible model server. By default docmatch looks for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` on port 8080, so documents stay on your machine. For scans, install Tesseract: `brew install tesseract` or `sudo apt install tesseract-ocr`.

```bash
uv run docmatch match invoices/*.pdf --catalog catalog.csv   # approve what is safe, queue the rest
uv run docmatch review --catalog catalog.csv                 # decide the rest
uv run docmatch export --out lines.csv
```

For another server, pass `--base-url` and `--model`, and put its key in the `DOCMATCH_API_KEY` environment variable.

## Limitations

- Every number here comes from generated documents. Measure on a sample of your own before approving anything automatically.
- Misread quantities on scans can be approved when nothing else on the line contradicts them. All 7 wrong approvals in the test are of this kind ([#14](https://github.com/noora-ekramy/docmatch/issues/14)).
- Arabic units and product words are handled in code, but there are no Arabic documents in the dataset yet, so accuracy on them is unknown ([#3](https://github.com/noora-ekramy/docmatch/issues/3)).
- Seller and buyer names sometimes include part of the address ([#10](https://github.com/noora-ekramy/docmatch/issues/10)).
- The review page has no login. It is for one person on their own computer.

## Status

Every step works and is measured. There is no release yet, so commands and file formats may still change.

## Development

```bash
uv run docmatch synth    # writes the catalog, ground truth and 300 PDFs to data/ in about 10 s
uv run pytest
uv run python scripts/eval_pipeline.py --check   # score the saved extractions, as CI does
```

The other scripts in `scripts/` re-measure one step each.

## License

MIT
