# Release Notes 2026-12-24 (v0.5.0)

**English** | [繁體中文](RELEASE_NOTES_20261224.zh-TW.md)

This release stops verifying Word files by having a model look at whole pages. v0.4.0 handed
every page to a model to compare with the source page: a Word report full of pictures took
hours, the model let misread words through, and it called things wrong that were right. v0.5.0
splits the verification of a Word file in two: text and tables are checked block by block
against the file itself by the program, and the lettering on each picture is read by three
readers, the draft changing only where the other two agree. For the same 61-page Word report
with 69 pictures the review went from unfinished after more than 5 hours to under a minute, and
the whole run to about 30 minutes. PDFs and scans are still verified page by page by a model,
but a repair now starts only where there is independent evidence.

Previous release: [Release Notes 2026-10-27 (v0.4.0)](RELEASE_NOTES_20261027.md).

## Highlights

### Word files: three readers for every picture (new)

- **Two more readers per picture.** The review model reads the original picture once more
  without seeing the draft (lettering only, `[?]` for what it cannot read), PaddleOCR reads it
  too, and both are compared with the draft line by line.
- **Changed only where two agree.** Where both others read a stretch of the draft another way
  and neither reads the draft's wording, the draft takes theirs; a line both of them have and
  the draft lacks is added. One differing reader changes nothing, and a word the document's own
  text writes is left alone. The first draft stays in `enrichments.jsonl`; every change is
  recorded with all three readings in `picture_corrections.json`.
- **Each picture is judged line by line.** A delivered line counts as checked only when another
  reader read it the same way, and is disputed when one of them read it otherwise. A disputed
  picture delivers only its caption and the lettering read off it, labelled not verified. This
  path starts no repairs.
- **A model reviewing itself does not count.** When the review model is the drafting model, its
  second reading is not taken as evidence, which leaves OCR as the only check. Measured with one
  model drafting and reviewing: 9 of the 30 pictures it passed had misread words.
- **Second readings run alongside drafting.** When the review model is not on the drafting
  model's server, the pictures are read again while the drafts are being written, so the review
  stage hardly waits for a model.
- Settings: `agentic.cross_reading` (on by default, native Word files only) and
  `agentic.review_concurrency` (requests sent to the review server at once, 4 by default).

### Word files: source pages judged block by block by the program (new)

- **Every paragraph and every table is proven on its own** against the text layer of the page
  Word renders, without a model. What a page shows beyond them (a printed line nobody parsed, a
  picture drawn in addition) is recorded for the page and no longer holds back the other blocks
  on it.
- **Only a page whose order is in doubt goes to a model as a whole**: when a page prints its
  text in another order than the file, comparing text cannot tell which is the reading order.
- **Blocks without text of their own are placed on a page too**: a chart by its title, a picture
  in a table by the pictures of its row, a picture kept as a drawing by the words the page
  prints, the rest by the placed blocks before and after them.

### Pictures Word keeps as drawings

- For a picture stored as vectors (EMF, or SVG beside a PNG, such as an embedded slide), the
  words its page prints are its own lettering and are used to check the delivery line by line.
- Lines the page prints inside the picture's frame that the draft lacks are added to that
  picture's lettering. Only missing lines are added; nothing already there is changed.

### Word parsing

- **Charts and SmartArt** are read from the data the file stores for them: a chart becomes a
  table, SmartArt a nested list. The newer chart kind of Word 2016 and later (chartEx) is not
  supported yet and is counted in the parse statistics.
- **Headings** come from outline levels and the file's own table of contents, no longer from
  style names alone.
- **Pictures in a first-page header or footer** are parsed as picture blocks (a logo on the
  cover, for instance).
- **A damaged picture or a very large body** no longer sends the whole file to PDF and OCR; the
  damaged picture is listed in the quality report.
- **Table names** are taken only when they look like one: a form's "date of filling: ..." line
  and a sentence that discusses the table no longer become its name.

### Checks and labels

- **Coverage is checked line by line.** A block used to pass with 2% of it missing, so a long
  block could lose a whole line; every line now has to be found, and missing ones are listed
  under `missing_lines` in `coverage.json`.
- **A last check against the Word file itself.** The file's text is read without the parser and
  compared with the delivery, which catches what the parser itself dropped; final validation
  fails when something is missing.
- **Labels name the evidence.** "Verified" now says what the picture was checked with, as in the
  table below. These labels speak of the lettering only; flowcharts, org charts and diagrams
  always carry "check its connections against the original". Every block has `evidence` in
  `processing_report.json`, and a picture's document has `review_evidence` in
  `documents_index.json`; the text in `documents/` and the chunks stays free of labels.

| Label | Meaning |
| --- | --- |
| `[Image content: automatic reading; lettering matches a second reading or OCR]` | Every delivered line was read the same way by another reader |
| `[Image content: automatic reading; part of the lettering matches a second reading or OCR, the rest is unchecked]` | Some lines were read the same way by another reader, the others only by the draft |
| `[Image content: automatic reading; lettering matches the text its source page prints]` | A picture kept as a drawing: every line is printed on the source page |
| `[Image content: automatic reading; a second reading or OCR read no lettering either]` | The picture has no lettering, and the other reader found none |
| `[Image content: automatic reading; lettering matches a second reading]` | Where a model reviews whole pages: the second reading agrees with the delivered lettering line by line |
| `[Image content: automatic reading; no error found against the source page]` | Only a model compared it with the source page; no independent evidence |

### Repairs need independent evidence

This applies to PDFs, scans, and Word files with `cross_reading` off.

- In the runs kept from earlier versions, repairs took 635 steps and 868 minutes, and 36 steps
  were kept. A repair now starts only where there is independent evidence
  (`agentic.repair_needs_evidence`, on by default): for a picture, OCR backing the wording of
  another reading; for a PDF page, text in the page's own text layer that was not delivered.
- The evidence decides the method instead of a model. A problem without evidence is delivered as
  it is and labelled not verified.
- A repair that loses wording which could be read before is taken back.
- A picture passes only when its lettering was really read a second time: a second reading that
  returns no lettering at all no longer counts as agreement.

### Delivered content

- Correct Traditional Chinese characters are no longer rewritten as if they were Simplified
  (范, 里, 娘, 雇, 余, 游 are converted only when the whole line is Simplified).
- A form field is marked required only where the source says so (必填, *, required); nothing is
  marked optional when the source is silent.
- Where a picture prints an English address, the Chinese one the model translated back from it
  was often wrong and is no longer delivered; the printed address stays.
- A picture's own document keeps repeated lines: when two cells of one picture print the same
  number, both lines are there.
- No chunk holds only a heading, and an overlong chunk is not cut right after a number.

### Models

- Models that always think first: once the server returns thinking, later calls get 4,096
  tokens on top of the limit, so a picture is not read twice because the first answer ran into
  it.
- On Ollama, drafting and reviewing both ask for thinking to be off.

### Evaluation and documentation

- The four public demos come with a transcript typed by hand, and the flowchart demo also lists
  the arrows the picture has and those it does not; score a run with
  `python -m app.eval.runner golden` (see `backend/docs/evaluation.md`).
- The README and the install guides describe the process as it is now, and
  `backend/docs/agentic-processing.md` opens with an overview by kind of file (Traditional
  Chinese).
- No demo was regenerated for this release; `examples/demos/` keeps the versions each demo
  states.

## Compatibility notes

- **Word files are verified differently by default.** To return to page-by-page review by a
  model, set `agentic.cross_reading` to `false` when creating a run.
- **Use a review model different from the drafting model** (`SEMARK_REVIEW_VLM_*`). When they
  are the same, only OCR can check a picture's lettering; without OCR configured, drafts are
  never corrected automatically.
- **The label wording in the reading copy changed.** Anything that reads the label strings in
  `delivery.md` has to follow; existing fields such as `image_label` and `review_status` are
  unchanged.
- **The Word parse cache is invalidated once**, so the first run of a Word file after upgrading
  parses it again. A Word file now yields more headings and blocks (charts, SmartArt, pictures
  in a first-page header), so its chunks differ from earlier versions.
- **Existing runs are not re-run automatically.**
- **Correction: the 6-hour limit covers review and repair only**; parsing and drafting are not
  counted. The v0.4.0 notes said they were, which did not match the program.

## Known limitations

- The three-reader path has been run for real on one report (61 pages, 69 pictures); everything
  else was validated by replaying stored data offline and with made-up documents. The new repair
  rule was validated offline only.
- Two readers agreeing is not proof: both can take one character for the same similar one.
- The review model is at the limit of its resolution on very small print; a line the three
  readers read three ways is only flagged, not read a third time.
- Nobody checks what the model says about a picture, how a chart's values belong together, or
  which box of a flowchart leads to which.
- The drafting model writes something different every time, so a rerun of the same document
  passes a few pictures more or fewer.
- Text in a first-page header or footer is not parsed yet; a page with such text is recorded as
  pending.
- A Word chart's values are not printed on the page, so charts stay pending, now with the reason
  stated.
- Pictures in PDFs get no second reading and are not repaired.
- For a picture kept as a drawing, the words its page prints only fill in missing lines and do
  not settle disputed ones; a very short number that happens to be part of another may not be
  added.
- A page whose order is in doubt is still reviewed as a whole by a model, and when the model
  does not pass it, its paragraphs are recorded as pending together.
