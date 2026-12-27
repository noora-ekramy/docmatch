# Case study: one scan, seven lines

This follows one purchase request from the test set, `doc-0015`, through every step. The document is generated, like all the data in this repo. A test checks that the decisions below are what the code really does.

![The scanned purchase request: tilted, specked, seven lines](case-study-scan.png)

## The problem

A supplier gets this scan and has to turn it into an order. Each line has to become one exact item out of a catalog of 2,000, where the same bulb exists from several brands and the same cable in four lengths. A wrong match ships the wrong product, so a system that is usually right isn't enough. It has to know which lines it can't be sure about.

## What happened to each line

| Line | As read | Decision | Why |
| ---: | --- | --- | --- |
| 1 | `USB-C Cord to USB-A 1 m White` | Review | It doesn't say the brand, and says "cord" where the item says "cable" |
| 2 | `EXTENSION CORD 4 WAY 1.5 M` | Review | 24 x 7.62 is not 182.64 |
| 3 | `PLENIX USB-C CABLE BLACK 1 M TO USB-A` | Approved: ITA-16295 | The code and the words agree |
| 4 | `Strenna LED Bulb 12 W E14 3000K` | Approved: ELE-18140 | Every word matches one item |
| 5 | `Teskel Alkaline Battery AAA x4` | Approved: ELE-43865 | `x4` is read as a pack of 4 |
| 6 | `ORVANE EXTN CORD 1.5 M 4 WAY` | Approved: ELE-58228 | `EXTN` is resolved to "extension" |
| 7 | `LED Bulb 12 W GULO 4000K x10 - new model` | Review | Five brands sell this bulb and the line names none |

All four approved lines have the right item and quantity. On the three that went to review, the right item was the first suggestion, though for line 7 that was luck: five items fit equally well.

## Three lines worth a closer look

**Line 2: the arithmetic caught a misread.** The page says 7.61. OCR read 7.62. The code on the line is a real catalog SKU, so the item was never in doubt, but 24 x 7.62 is 182.88 and the page says 182.64. docmatch doesn't guess which of the three numbers is wrong. It shows the line to a person.

**Line 4: the code was no help.** The page prints `IT-46510`, which isn't a catalog SKU, and OCR misread it as `IT-46516`. The words alone name one item exactly, so the line could still be approved.

**Line 7: one repair, one honest stop.** OCR turned `GU10` into `GULO`, and docmatch put it back because `GU10` is a word the catalog uses. That still leaves the same bulb from Brevik, Durovan, Mirabo, Teskel and Zantor. The document doesn't say which one was wanted, so no amount of searching can. A person has to know, or ask.

## The same thing over 198 documents

| | Lines |
| --- | ---: |
| Printed on the documents, or invented by the model | 2,018 |
| Approved without a person | 1,389 |
| of those, wrong catalog item | 0 |
| of those, wrong quantity | 7 |
| Left for a person | 629 |

The seven mistakes are all on scans, where the quantity was misread. Three of those lines have no prices to check it against, and on the other four the misread numbers still agree with each other. Line 2 above was caught because its numbers didn't.

Without these checks, taking the best guess every time would have been right for 79.5% of lines, with 381 wrong items.

## What this doesn't show

The documents and the catalog are synthetic and tidy. Real suppliers are messier, so expect fewer approvals, and check the approved lines on a sample before trusting them.

## Reproduce it

```bash
uv sync
uv run python scripts/trace_document.py doc-0015          # the table above
uv run python scripts/eval_pipeline.py --check            # the 198 documents
```
