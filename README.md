# Document intelligence pipeline

A preprocessing pipeline that turns messy real-world documents (old scanned Federal Reserve
minutes, modern SEC filings with dense tables) into structured, chunked text, plus a RAG layer on
top that answers questions against them with citations back to source chunks.

Everything here was run against real documents and the numbers below are the actual measured
results, not estimates. Where something didn't work well, that's stated plainly rather than
smoothed over.

## Why this exists

OCR on a real scanned document is not "run Tesseract and get text." Old scans are skewed, noisy,
faded, or already-binarized in ways that change what actually helps. Preprocessing choices that
work on one document type can do nothing on another, and the only way to know is to measure both
conditions against a real transcription, which is what this project does.

Layout matters for a related reason: a 10-Q with 200+ tables loses almost all of its useful
content if you flatten every page into one blob of text. A number is only meaningful next to its
row and column label. Chunking that respects paragraph, header, and table boundaries keeps that
structure intact going into retrieval; chunking that doesn't turns "Revenue $447,103" into a
stray number floating near a hundred other stray numbers.

RAG (retrieval-augmented generation) is the same idea applied to the answer, not just the text.
Instead of asking Claude "what was the Fed's policy discussion in August 1956" and trusting
whatever it recalls from training, this pipeline retrieves the actual paragraphs from the actual
document and tells the model to answer only from those, and to say so when they don't contain the
answer. That's the difference between a grounded answer and a plausible-sounding guess.

## What's in here

- `src/` -- ingestion, OCR, image preprocessing, text normalization, tokenization, layout
  parsing, chunking, local embeddings, vector store, retrieval, generation
- `eval/documents/` -- 5 real documents (see below)
- `eval/ground_truth/` -- hand-transcribed reference text for OCR accuracy measurement
- `eval/qa_pairs.json` -- 14 question/answer pairs grounded in the actual document content
- `eval/evaluate_ocr.py`, `eval/evaluate_rag.py` -- the scripts that produced the numbers below
- `tests/` -- unit tests for every preprocessing step, chunking, layout, and retrieval, all
  running in mock mode or against local models only

## The test documents

Three historical FOMC meeting minutes, downloaded from
[fraser.stlouisfed.org](https://fraser.stlouisfed.org/):

- `fomc_1940-09-27.pdf` -- September 27, 1940
- `fomc_1956-08-21.pdf` -- August 21, 1956
- `fomc_1958-05-27.pdf` -- May 27, 1958

These are genuine scanned typewriter documents, decades old, and a good stress test for OCR.

Two recent SEC filings, sourced from [SEC EDGAR](https://www.sec.gov/edgar):

- `ibm_10k_2024.pdf` -- IBM's FY2024 Form 10-K
- `rpc_10q_2025q3.pdf` -- RPC, Inc.'s Q3 2025 Form 10-Q

One wrinkle worth stating plainly: modern EDGAR filings are served as HTML, not PDF. Both of
these were fetched as the real `.htm` filing documents from EDGAR and converted to PDF with
headless Chrome so the layout parser has real, complex, table-heavy PDFs to work against. IBM's
income statement specifically is filed as a separate XBRL-rendered fragment (`R3.htm`) rather than
inline in the main document body, since IBM's 10-K incorporates its financial statements by
reference -- that fragment was fetched and appended as the last page of the PDF so the actual
revenue and net income figures are present in the file the pipeline ingests.

Ground truth for each document is one hand-transcribed paragraph or table, read directly off the
rendered page image, not derived from any OCR output.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
brew install tesseract   # or apt-get install tesseract-ocr
cp .env.example .env     # fill in ANTHROPIC_API_KEY for real generation
```

## Running in mock mode (no API key needed, $0)

Ingestion, OCR, preprocessing, chunking, and embedding never touch the API regardless of mode --
only the generation step does, and mock mode fakes that too.

```bash
python scripts/ingest_documents.py --reset
python scripts/run_query.py "What was IBM's total revenue for fiscal year 2024?" --mock
python eval/evaluate_rag.py --mock --yes
```

## Running for real

Drop `--mock` and make sure `ANTHROPIC_API_KEY` is set. A single query prints its estimated cost
first:

```bash
python scripts/run_query.py "What was IBM's total revenue for fiscal year 2024?"
```

A full eval run against all 14 questions prints a ceiling cost estimate and asks for confirmation
before spending anything:

```bash
python eval/evaluate_rag.py --model claude-haiku-4-5
```

## Measured OCR accuracy

`eval/evaluate_ocr.py` runs each of the three FOMC scans through four conditions -- image
preprocessing on/off crossed with text normalization on/off -- and compares the output to the
hand-transcribed ground truth with word error rate (WER) and character error rate (CER).

| Condition | avg WER | avg CER |
|---|---|---|
| raw (no preprocessing, no normalization) | 0.329 | 0.170 |
| image preprocessing only | 0.329 | 0.170 |
| text normalization only | 0.195 | 0.155 |
| both | 0.195 | 0.155 |

Image preprocessing (deskew, denoise, CLAHE contrast, adaptive binarization) made **no measurable
difference** on this dataset. That's a real result, not a bug -- I checked. FRASER's scans turn
out to already be pure 1-bit bitonal images (exactly 2 gray values per page, confirmed
programmatically) with under half a degree of skew. There's no continuous-tone noise or contrast
degradation left for those techniques to fix; whatever cleanup FRASER did decades ago already
took care of it. The image preprocessing code is real and does work -- `tests/test_image_preprocessing.py`
verifies each step against synthetic noisy/rotated input where the effect is unambiguous -- it
just doesn't happen to matter for these particular scans.

All of the real improvement came from text normalization: dehyphenating line-wrapped words and
collapsing whitespace cut average WER by more than 40% (0.329 to 0.195). Tesseract reads
typewriter text quite well already; its main systematic error on this corpus was splitting words
across line breaks and misreading the hyphen itself (e.g. "de-cline" came out as "deo\ncline" --
the hyphen glyph was misread as an "o", which a hyphen-only dehyphenation rule can't catch).

The `fomc_1958-05-27.pdf` sample is the outlier (WER 0.48-0.60 even after normalization) -- its
source page happens to have heavier, more irregular ink density than the other two, and no amount
of post-hoc text cleanup fixes an OCR misread of an actual character, only a misplaced line break.

## Measured RAG quality

`eval/evaluate_rag.py --model claude-haiku-4-5` ran all 14 questions for real: real retrieval,
real embeddings, and real generation against the Claude API (14 queries, $0.028 total).

- **recall@4: 11/14 (78.6%)** -- did a chunk from the actual source document show up in the top 4
  retrieved chunks
- **mean answer similarity: 0.524** (cosine similarity between the generated answer and the
  expected answer, using the same local embedding model)
- by question type: synthesis 3/3 recall, unanswerable 1/2 recall, extractive 7/9 recall

Three retrieval misses:

- One question about the August 1956 FOMC minutes retrieved only the May 1958 minutes. All three
  FOMC documents use nearly identical boilerplate economic-report phrasing ("farm marketings",
  "cash receipts", "per cent above a year ago"), and the small local embedding model
  (`all-MiniLM-L6-v2`) sometimes can't tell two different months of the same recurring report
  apart from phrasing alone.
- A question about how Mr. Draper voted on a 1940 resolution retrieved the 1956 and 1958 minutes
  instead of the 1940 document. Same root cause: generic procedural language doesn't give the
  embedding model much to distinguish on.
- A question about the discount rate discussed in the May 1958 minutes retrieved only the 1956
  minutes. Here generation still did the right thing: instead of answering from the wrong
  document, it said the sources didn't contain the answer.

That last case points at the more important finding. Generation never hallucinated a wrong number
across all 14 questions, even when retrieval hadn't surfaced the answer. On both unanswerable
questions and on several extractive questions where the correct document was retrieved but the
specific paragraph or table row with the exact figure wasn't (IBM's total revenue, IBM's net
income, RPC's total revenue), Claude said the sources didn't contain the figure rather than
guessing. That's the right behavior for a grounded system, but it means the failure mode isn't
generation making things up, it's retrieval not chunking finely enough around dense numeric
tables. The layout parser does get tables out intact (RPC's 10-Q alone produced 203 distinct table
chunks); the gap is in how well the small local embedding model represents a numerically-dense
table row next to a plain-English question asking for that number.

The full per-question breakdown, including every generated answer next to its expected answer, is
in `eval/rag_eval_results.json`.

## Honest limitations

- Table detection depends on pdfplumber finding either ruled lines or clear whitespace alignment.
  It caught 203 tables in the RPC filing but missed the one table that mattered most in the IBM
  filing (the income statement), because that page was rendered from HTML/CSS without visible
  grid lines and came out as a run of separate text blocks instead of one table block. The content
  is still there and still retrievable, just chunked as consecutive paragraphs rather than a
  clean table.
- None of the five real documents are actually multi-column, so the multi-column detection code
  is verified with a synthetic unit test, not against real multi-column content. It works on the
  geometry it's given; it just hasn't been exercised on a real multi-column scan.
- The character-confusion fixes in text normalization are intentionally narrow (a handful of
  unambiguous patterns like a lone "|" misread as "I"). Broader character-substitution rules
  looked tempting but risk corrupting correctly-read text more often than they fix genuine errors,
  so they were left out rather than added on the assumption they'd help.

## Configuration

`config.yaml` holds every tunable: OCR language/PSM/DPI, which preprocessing steps run, chunk
size and overlap, the embedding model, retrieval `top_k`, the generation model and its allowed
list, and the per-model pricing table used for cost estimates. `MOCK_MODE=true` in the
environment forces every script into mock mode regardless of flags.
