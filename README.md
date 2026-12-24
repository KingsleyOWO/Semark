# Semark

**English** | [繁體中文](README.zh-TW.md)

> Turn PDFs, Word files, slides and images into RAG-ready Markdown, checked page by page against the source, with every part labelled verified or not.

Semark is a self-hosted document processing service. It extracts text, tables and pictures with MinerU and native Word parsing, then hands forms, flowcharts, charts and software screenshots to the vision model you choose (local Ollama or any OpenAI-compatible API). Finally it compares every page with the source and ships Markdown and chunks you can import into a knowledge base as they are.

![Semark turns screenshots into retrievable, grounded text](docs/assets/outreach/semark-vlm-screenshot-before-after.png)

## What makes it different

- **No source text goes missing.** Before delivery, every paragraph of the source is checked against the delivered documents and chunks, and the result goes into the quality report. Missing text is restored during review or clearly flagged; it never disappears silently.
- **It reads pictures.** Forms, flowcharts, charts and UI screenshots become retrievable text: fields, branch conditions, highlighted buttons and menu paths are kept. When the parser merges a table's columns, the grid is rebuilt from the table image.
- **Page-by-page verification, honest labels.** In a Word file, text and tables are checked block by block against the file itself, and the lettering on each picture is read by three readers (the draft, the review model reading again without seeing the draft, and OCR); the draft is changed only where the other two agree. For PDFs and scans a model compares each source page with what was actually delivered, and an error is fixed and checked again only where independent evidence shows it. Unreadable regions are marked as unreadable instead of guessed; pictures that could not be verified keep only the lettering read off them and are labelled "not verified" in the reading copy.
- **Your data stays with you.** Everything can run on your machine or LAN; no document leaves it unless you configure a remote endpoint.

## See it in action

Each demo puts a public source page next to Semark's output. The walkthroughs are in [docs/DEMOS.md](docs/DEMOS.md); the files are in `examples/demos/`.

| Pain point | What Semark does | Demo |
| --- | --- | --- |
| Screenshots in manuals are invisible to retrieval: menu names, highlights and field hints are just pixels | Screenshots become semantic descriptions, menu/button paths and on-screen text checked against the page | [Traditional Chinese screenshot guide](docs/DEMOS.md#traditional-chinese-screenshot-guide-treasury-payment-slips) |
| Flowcharts lose their decision logic once flattened to text | Conditions, branches and responsible parties as structured Markdown | [Traditional Chinese flowchart](docs/DEMOS.md#traditional-chinese-flowchart-sexual-harassment-complaint-workflow) |
| Screenshot-heavy pages get misclassified and OCR noise leaks into the knowledge base | Rebuilt as a clean step-by-step guide; decorative icons filtered out | [English screenshot guide](docs/DEMOS.md#english-screenshot-guide-va-portal-login) |
| Form OCR is a flat soup of fields | Purpose, rules, grouped fields and legal notes in a fixed layout | [English form](docs/DEMOS.md#english-form-uscis-g-1145) |

## Quickstart

You need Docker. For local models, install Ollama on the host and pull a model first:

```bash
git clone https://github.com/KingsleyOWO/Semark.git
cd Semark

export SEMARK_VLM_BASE_URL=http://host.docker.internal:11434/v1
export SEMARK_VLM_API_KEY=ollama
export SEMARK_VLM_MODEL=your-vision-model

docker compose up --build
```

Open `http://localhost:5070`, upload a document, select it and run `accurate`. When it finishes, compare source pages and output in `Viewer`, and download Markdown, DOCX or TXT from document management.

- On Linux/WSL, if the container cannot reach Ollama on the host, use `docker compose -f docker-compose.full.host.yml up --build`.
- For a cloud model, set `SEMARK_VLM_BASE_URL` and the API key to your provider's values.
- Verification can use its own model (`SEMARK_REVIEW_VLM_*`); without one it uses the same model. A different model from the drafting one is recommended: a model reading its own draft again tends to misread the same word the same way, so in that case its second reading is not counted as evidence and only OCR is.
- Local installs, a warm MinerU service, ports and host names, and the bundled samples are covered in [docs/INSTALL.md](docs/INSTALL.md).

> **Your data lives in Docker volumes.** `docker compose down -v` permanently deletes every uploaded document and result; use `docker compose down` without `-v` when upgrading.

## How it works

1. **Parse**: MinerU extracts text, layout and tables from PDFs and images; Word files are read from their native structure (converted to PDF only if that fails).
2. **Visual enrichment**: the vision model reads forms, flowcharts, charts and screenshots; tables with merged columns get their grid rebuilt from the image.
3. **Package**: a main document plus separately retrievable documents for forms, tables, flowcharts and pictures, with chunks and source maps.
4. **Verify page by page**: every page and every block is listed; how it is checked depends on the file.
   - **Word files**: text and tables are compared block by block with the file's own text layer, without a model. Each picture is read once more by the review model, which does not see the draft, and by OCR, and the three readings of its lettering are compared line by line: where the other two agree against the draft the draft is corrected, and a line both of them read that the draft lacks is added. For a picture Word keeps as a drawing (an embedded slide, for instance), words the page prints inside its frame that the draft lacks are added to it as well. Only a page whose printed order differs from the file's order is given to a model as a whole.
   - **PDFs, scans and images**: a model compares the source page with what was delivered. Text the page's own text layer holds and the delivery lacks is restored, then the output is rebuilt and checked again; anything else without independent evidence is left as it is, delivered and labelled not verified.
5. **Final validation**: source coverage, verification records and delivered content must agree before the result is published.

Details and settings: [backend/docs/agentic-processing.md](backend/docs/agentic-processing.md) (Traditional Chinese).

## What you get

- `documents/`: the package to import into RAG — `main.md` plus a document for each picture, table and form. Its text stays clean; verification status is kept as metadata.
- `chunks.jsonl`: ready-made chunks, each carrying its source block IDs.
- `delivery.md`: a reading copy with each picture's verification status in front of it.
- Quality and coverage reports: which pages are verified or pending, and whether all source text was delivered.

Labels you will see in the reading copy:

| Label | Meaning |
| --- | --- |
| `[Image content: automatic reading; lettering matches a second reading or OCR]` | A picture in a Word file: every delivered line was read the same way by another reader (the review model's second reading, or OCR). What the model wrote about the picture is not covered |
| `[Image content: automatic reading; part of the lettering matches a second reading or OCR, the rest is unchecked]` | Some lines were read the same way by another reader, the others only by the draft; no line was read differently |
| `[Image content: automatic reading; lettering matches the text its source page prints]` | A picture Word keeps as a drawing: every delivered line is printed on the source page |
| `[Image content: automatic reading; a second reading or OCR read no lettering either]` | The picture has no lettering, and the other reader found none |
| `[Image content: automatic reading; lettering matches a second reading]` | A Word page a model reviewed as a whole (or `agentic.cross_reading` turned off): the picture was read a second time without seeing the first result, and the lettering agrees line by line |
| `[Image content: automatic reading; no error found against the source page]` | The model compared it with the source page and found nothing wrong; there is no independent evidence. Pictures in PDFs and scans currently all get this one |
| `…; check its connections against the original` | Added to flowcharts, org charts and diagrams: which box leads to which was not checked arrow by arrow |
| `[Image content: automatic reading, not verified]` | It could not be checked, or the readers read one of its lines differently; only its caption and the lettering read off it are kept |
| Unreadable-region marker | Part of the picture could not be read reliably and is left out instead of guessed |
| Incomplete-page marker | Part of that source page was not verified |

These labels speak of the lettering only. Traditional Chinese output uses the equivalent labels, such as 〔圖片內容：自動辨識；文字與第二次讀圖或文字辨識相符〕.

## Processing time and limits

- **For a Word file nearly all the time goes to drafting.** Example: a 61-page Word report with 69 pictures, drafted by a local vision model on one DGX Spark and reviewed by a model on a second machine, took about 30 minutes in all: 29 minutes of drafting and under a minute of review. When the review model is not on the drafting model's server, the pictures are read a second time while the drafts are being written.
- **PDFs and scans are verified page by page by a model, which is slower.** Review and repair of a document get 6 hours by default (parsing and drafting are not counted); verification stops when that runs out. Example (measured with v0.4.0, when Word files took this path too): a 97-page report full of pictures took about 2 hours to draft and 4.3 hours to verify with a local 27B vision model. To go faster, lower the limit or set `agentic.mode` to `off` when creating the run (see [the docs](backend/docs/agentic-processing.md)).
- **Not every page is guaranteed to pass.** Of the 61 pages of the report above 35 passed; the other 26 were recorded as pending, mostly because the readers read one line of a picture differently, and 328 of its 335 blocks were fit for retrieval. A pending or unverified page is never counted as passed — the same goes for pages the time limit did not reach.
- **Results depend on the model.** Nobody checks what the model says about a picture (calling doughnuts cream puffs) or which box of a flowchart leads to which, so a mistake there may slip through; lettering and numbers face stricter checks, but two readers agreeing is not proof. The drafting model writes something different every time, so a rerun of the same document passes a few pictures more or fewer.
- **OCR is an optional third reader.** If PaddleOCR is available (`SEMARK_OCR_PYTHON_PATH` points at a Python with `paddleocr`), a Word picture's draft is corrected only where the review model and OCR agree; without OCR the lettering is checked but never changed. The default Docker image does not include it.
- **Screenshots can carry personal data.** Personal-information masking is on by default, but it is a last line of pattern matching; the reliable way is to blank personal content before uploading. See [docs/DEMOS.md](docs/DEMOS.md#screenshots-and-personal-information).

## Changes since v0.4.0

No version has been released after v0.4.0 yet; the main branch already has the following (pipeline v20.40):

- **Three readers for a Word file's pictures.** The review model's second reading, OCR and the draft are compared line by line, and the draft changes only where the other two agree; pages of source text are judged block by block by the program instead of being handed whole to a model. For the same 61-page report the review went from unfinished after more than 5 hours to under a minute.
- **Pictures kept as drawings.** For a picture Word stores as vectors (EMF, or SVG beside a PNG) the words its page prints are used to check it, and those printed inside its frame that the draft lacks are added to it.
- **Word parsing.** Charts and SmartArt are read from the data the file stores for them; headings come from outline levels and the file's own table of contents; pictures in a first-page header or footer are parsed; one damaged picture no longer sends the whole file to OCR.
- **Stricter coverage.** Every line of the source is looked for in the delivery (it used to be 98% of each block), and the final check reads the Word file itself rather than the parse of it.
- **Labels name the evidence.** Each picture's label says what it was checked with; flowcharts and org charts always carry the note that their connections were not checked.
- **Repairs need independent evidence.** A repair starts only where there is some (OCR backing another reading, or text in the page's own text layer that was not delivered), and the evidence decides the method instead of a model; a problem without evidence is delivered as it is and labelled not verified.
- **Other fixes.** A form field is marked required only where the source says so; correct Traditional Chinese characters are no longer rewritten as if they were Simplified; a Chinese address the model translated back from a printed English one is not delivered; no chunk holds only a heading.

Reasons, measurements and limits for each are in [backend/docs/agentic-processing.md](backend/docs/agentic-processing.md) (Traditional Chinese).

## Supported formats

PDF, DOC/DOCX, PPT/PPTX, XLS/XLSX, ODT/ODP/ODS, HTML, PNG/JPG. Output language can be `auto`, `zh-TW` or `en`; proper nouns can stay in English.

## Security

The service is meant for a local machine or a trusted network. The API has no authentication; do not expose it to the internet. Other settings are in [docs/INSTALL.md](docs/INSTALL.md).

## License

Semark's own source code is released under the Apache License 2.0; see `LICENSE`. Third-party components keep their own licenses: PyMuPDF/MuPDF is AGPL-3.0 or commercial, and MinerU, model weights and cloud providers have their own terms. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## More documentation

- [Installation, configuration and deployment](docs/INSTALL.md)
- [Demo comparisons](docs/DEMOS.md)
- [Verification and repair: an overview of the current process, then a record of every version](backend/docs/agentic-processing.md) (Traditional Chinese)
- [Release Notes 2026-10-27 (v0.4.0)](RELEASE_NOTES_20261027.md)
