"""A Word document's pictures are read by three readers, and the review writes what two of them agree on.

Run of 2026-12-23 (61 pages, 69 pictures): the review took 5 h 15 min and confirmed 12 pictures. It
asked a model to audit 51 pages whose text Word itself supplies, recorded 54 lines on which the second
reading and PaddleOCR agreed against the draft, then spent 111 minutes on 29 repairs and kept none.
Here the draft is corrected where both other readers read it otherwise, each delivered line is judged
by whether another reader reads it, and a page whose text the text layer proves is not sent to a model.
"""
import json

import fitz
import pytest
from PIL import Image

from app.config import AgenticConfig, PipelineConfig, VLMConfig
from app.models.document_ir import Block, BlockType
from app.pipeline.agentic import ModelOutputError
from app.pipeline.document_review import DocumentReview
from app.pipeline.final_delivery import finalize_delivery
from app.pipeline.review_policy import picture_content_confirmed
from app.pipeline.review_sources import SourceInventory
from tests.test_document_review import AuditModel
from tests.test_native_page_review import _word_fixture

TEXTS = ["一、活動成果", "本季於三家門市舉辦週年慶活動。"]
CAPTION = "週年慶活動海報"


def config(**values):
    """A review model other than the drafting one, as the readings are only worth something then."""
    settings = {"review_vlm": VLMConfig(model="second-reader", base_url="http://second-machine.test/v1"),
                **{k: values.pop(k) for k in ("review_vlm",) if k in values}}
    return PipelineConfig(agentic=AgenticConfig(**values), **settings)


def package(root, ir):
    """What the package and chunk stages write, as far as the review reads it: pictures from their drafts."""
    outputs = root / "outputs"
    (outputs / "documents").mkdir(parents=True, exist_ok=True)
    drafts = {}
    if (outputs / "enrichments.jsonl").is_file():
        drafts = {r["block_id"]: r["output"] for r in map(json.loads, (outputs / "enrichments.jsonl").read_text().splitlines())}
    texts, assets = {}, []
    for block in ir.blocks:
        if block.type != BlockType.IMAGE:
            texts[block.block_id] = block.get_text()
            continue
        draft = drafts.get(block.block_id, {})
        texts[block.block_id] = "\n".join([draft.get("semantic_caption", ""), *draft.get("all_text", [])]).strip()
        assets.append({"type": "figure_asset", "asset_id": "fig-" + block.block_id, "block_id": block.block_id,
                       "image_type": draft.get("image_type", "other"), "all_text": draft.get("all_text", []),
                       "retrieval_text": texts[block.block_id]})
    (outputs / "assets_index.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in assets))
    (outputs / "documents/main.md").write_text("\n\n".join(texts[b.block_id] for b in ir.blocks))
    (outputs / "chunks.jsonl").write_text("\n".join(json.dumps({
        "chunk_id": b.block_id, "block_ids": [b.block_id], "page_indices": [b.page_idx], "content": texts[b.block_id],
    }, ensure_ascii=False) for b in ir.blocks))
    (outputs / "quality_gate.json").write_text('{"status":"pass","issues":[],"stats":{}}')


class Readers(AuditModel):
    """The review model: transcribes each picture as told, and audits a page like the stock test model."""

    def __init__(self, readings, **options):
        super().__init__(**options)
        self.readings = readings

    def asked(self, task):
        return [call for call in self.calls if call[0] == task]

    async def query(self, task, payload, image, schema):
        if task != "transcribe_picture":
            value, tokens = await super().query(task, payload, image, schema)
            for finding in value["blocks"]:
                finding.update(context_complete=True)
            return value, tokens
        self.calls.append((task, payload, image))
        reading = self.readings[image[0].name]
        if isinstance(reading, Exception):
            raise reading
        return {"items": [{"source_id": "image0", "kind": "transcription", "complete": True,
                           "observation": "Poster.", **reading}]}, 50


class Run:
    """One Word page of two paragraphs and one picture, drafted, packaged and ready for its review."""

    def __init__(self, tmp_path, monkeypatch, drafted, reading, ocr, *, texts=TEXTS, printed=None, **settings):
        from app.adapters import ocr as ocr_adapter

        self.root, self.settings = tmp_path, settings
        self.ir, self.word = _word_fixture(tmp_path, monkeypatch, [list(texts if printed is None else printed)], texts)
        picture = tmp_path / "agentic/evidence/poster.png"
        picture.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (700, 360), "white").save(picture)
        with fitz.open(tmp_path / "rendered.pdf") as pdf:
            pdf[0].insert_image(fitz.Rect(60, 200, 340, 344), filename=str(picture))
            pdf.saveIncr()
        self.ir.blocks.append(Block(block_id="pic", type=BlockType.IMAGE, page_idx=0, reading_order=2, payload={
            "img_path": "images/poster.png", "caption": "", "word_source": {"source": "native_docx", "block_index": 2}}))
        (tmp_path / "outputs").mkdir(exist_ok=True)
        (tmp_path / "outputs/enrichments.jsonl").write_text(json.dumps({
            "block_id": "pic", "kind": "figure_description", "input": {"asset_path": str(picture)},
            "output": {"semantic_caption": CAPTION, "image_type": "other", "structured_content": "",
                       "all_text": list(drafted), "facts": [], "keywords": []}}, ensure_ascii=False) + "\n")
        package(tmp_path, self.ir)
        prepare = SourceInventory.prepare
        # Pictures mapped to the page; the original each was matched to; exports of unmatched ones; conversions made.
        self.on_page, self.originals, self.exports, self.prepared = ["pic"], {"pic": picture}, {}, 0

        async def with_picture(inventory, **kwargs):
            self.prepared += 1
            await prepare(inventory, **kwargs)
            for bid in self.on_page:
                inventory.mapping[bid] = [0]
            inventory.word_images = dict(self.originals)
            for name, source in self.exports.items():
                (inventory.directory / name).write_bytes(source.read_bytes())
        monkeypatch.setattr(SourceInventory, "prepare", with_picture)

        async def read_ocr(source, region, scale, folder, *, timeout=90):
            return {"status": "ok", "lines": [{"text": text, "score": 0.98} for text in ocr]}
        monkeypatch.setattr(ocr_adapter, "read_ocr", read_ocr)
        monkeypatch.setattr(ocr_adapter, "ocr_python", lambda: "/usr/bin/python3")
        self.model = Readers({"poster.png": reading if isinstance(reading, Exception) else {"text": reading}})
        self.rebuilt = 0

    def add_picture(self, bid, name=None, drafted=()):
        """One more picture on the page; without a file name the review finds no original of it."""
        order = len(self.ir.blocks)
        self.ir.blocks.append(Block(block_id=bid, type=BlockType.IMAGE, page_idx=0, reading_order=order, payload={
            "img_path": f"images/{name or bid}", "caption": "", "word_source": {"source": "native_docx", "block_index": order}}))
        self.on_page.append(bid)
        if name:
            picture = self.root / "agentic/evidence" / name
            Image.new("RGB", (700 + order, 360), "white").save(picture)
            self.originals[bid] = picture
            self.model.readings[name] = self.model.readings["poster.png"]
            with fitz.open(self.root / "rendered.pdf") as pdf:
                pdf[0].insert_image(fitz.Rect(60, 360 + 12 * order, 200, 372 + 12 * order), filename=str(picture))
                pdf.saveIncr()
        with (self.root / "outputs/enrichments.jsonl").open("a") as drafts:
            drafts.write(json.dumps({"block_id": bid, "kind": "figure_description", "input": {}, "output": {
                "semantic_caption": CAPTION, "image_type": "other", "structured_content": "",
                "all_text": list(drafted), "facts": [], "keywords": []}}, ensure_ascii=False) + "\n")
        package(self.root, self.ir)

    async def review(self):
        async def rebuild(repaired):
            self.rebuilt += 1
            package(self.root, repaired)

        self.settings = config(**self.settings) if not isinstance(self.settings, PipelineConfig) else self.settings
        self.output, self.report = await DocumentReview(self.settings, self.model, self.model).run(
            self.ir, self.root, source_path=self.word, rebuild=rebuild)
        self.page = self.report["pages"][0]
        self.blocks = {b["block_id"]: b for b in self.report["blocks"]}
        return self

    def delivered(self):
        return (self.root / "outputs/documents/main.md").read_text()

    def confirmed(self):
        return picture_content_confirmed(self.page, "pic", {"pic"}, self.delivered())


POSTER = ["晴空茶坊 桂花烏龍", "週年慶全館八折"]


@pytest.mark.asyncio
async def test_a_word_both_other_readers_read_otherwise_is_corrected_in_what_is_delivered(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, ["晴空茶坊 桂花鳥龍", "週年慶全館八折"], "\n".join(POSTER), POSTER).review()

    assert "晴空茶坊 桂花烏龍" in run.delivered() and "桂花鳥龍" not in run.delivered()
    assert run.rebuilt == 1
    changes = json.loads((tmp_path / "outputs/picture_corrections.json").read_text())
    assert changes["summary"]["corrections"] == 1
    assert changes["pictures"]["pic"]["corrections"][0]["corrected_line"] == "晴空茶坊 桂花烏龍"


@pytest.mark.asyncio
async def test_a_page_of_word_text_and_a_picture_its_readers_agree_on_is_verified_without_a_page_audit(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER).review()

    assert [call[0] for call in run.model.calls] == ["transcribe_picture"]
    assert (run.page["status"], run.page["reason"]) == ("verified", "native_text_and_picture_lettering_match")
    assert all(run.blocks[bid]["rag_eligible"] for bid in ("b0", "b1", "pic"))
    assert run.rebuilt == 0
    assert run.confirmed()


@pytest.mark.asyncio
async def test_a_line_one_reader_reads_otherwise_holds_its_picture_and_nothing_else(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, [*POSTER, "雲朵水餉買二送一"], "\n".join(POSTER), [*POSTER, "雲朵水餃買三送一"]).review()

    assert not run.confirmed()
    assert (run.page["status"], run.page["reason"]) == ("needs_review", "picture_lettering_unconfirmed")
    assert [(i["block_id"], i["failure_kind"]) for i in run.page["image_issues"]] == [("pic", "reading_disagreement")]
    assert "雲朵水餉買二送一" in run.page["image_issues"][0]["detail"] and "雲朵水餃買三送一" in run.page["image_issues"][0]["detail"]
    assert run.blocks["b0"]["rag_eligible"] and run.blocks["b1"]["rag_eligible"] and not run.blocks["pic"]["rag_eligible"]
    assert run.model.asked("audit_page") == []


@pytest.mark.asyncio
async def test_a_picture_no_other_reader_could_read_is_not_confirmed(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, POSTER, "", []).review()

    assert not run.confirmed()
    assert [i["failure_kind"] for i in run.page["image_issues"]] == ["unread_lettering"]
    assert run.model.asked("audit_page") == []


@pytest.mark.asyncio
async def test_each_picture_is_judged_line_by_line_in_the_review_record(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, [*POSTER, "本活動主辦單位保留修改權利"], "\n".join(POSTER), POSTER).review()

    verdict = run.page["picture_lettering"]["pic"]
    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "lettering_partial")
    assert verdict["alone"] == ["本活動主辦單位保留修改權利"]
    assert run.page["picture_readings"]["pic"]["text"] == "\n".join(POSTER)
    assert run.confirmed()


@pytest.mark.asyncio
async def test_a_printed_line_nobody_parsed_holds_its_page_and_none_of_the_blocks_on_it(tmp_path, monkeypatch):
    # Until 2026-12-24 such a page went to a model audit: 7 of 61 pages did, and the audit failed 5 of them.
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER,
                    printed=[*TEXTS, "活動期間：三月一日至三月七日"]).review()

    assert [call[0] for call in run.model.calls] == ["transcribe_picture"]
    assert (run.page["status"], run.page["reason"]) == ("needs_review", "native_text_unproven")
    assert run.page["review"]["issues"] == ["printed line not in the parse: 活動期間三月一日至三月七日"]
    assert all(run.blocks[bid]["rag_eligible"] for bid in ("b0", "b1", "pic"))
    assert run.page["picture_lettering"]["pic"]["evidence"] == "lettering_match" and run.confirmed()


@pytest.mark.asyncio
async def test_a_paragraph_the_page_does_not_print_is_held_alone(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER,
                    printed=[TEXTS[0], "本季於三家門市舉辦"]).review()

    assert run.model.asked("audit_page") == []
    assert (run.page["status"], run.page["reason"]) == ("needs_review", "native_text_unproven")
    assert [b for b in ("b0", "b1", "pic") if run.blocks[b]["rag_eligible"]] == ["b0", "pic"]
    finding = next(f for f in run.page["review"]["blocks"] if f["block_id"] == "b1")
    assert finding["status"] == "needs_review" and "not printed on its source page(s): 本季於三家門市" in finding["observation"]
    assert run.page["review"]["issues"] == ["b1: not printed on its source page(s): 本季於三家門市舉辦週年慶活動"]


@pytest.mark.asyncio
async def test_paragraphs_the_page_prints_in_another_order_are_left_to_a_page_audit(tmp_path, monkeypatch):
    # Which order is read is the one thing a comparison of strings cannot say.
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, printed=list(reversed(TEXTS))).review()

    assert [call[0] for call in run.model.calls] == ["transcribe_picture", "audit_page"]
    assert (run.page["status"], run.page["reason"]) == ("verified", "source_and_delivery_checked")
    assert run.page["picture_lettering"]["pic"]["evidence"] == "lettering_match"


@pytest.mark.asyncio
async def test_a_page_audit_does_not_overrule_a_line_another_reader_disputes(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, [*POSTER, "雲朵水餉買二送一"], "\n".join(POSTER), [*POSTER, "雲朵水餃買三送一"],
                    printed=list(reversed(TEXTS))).review()

    assert len(run.model.asked("audit_page")) == 1
    assert not run.confirmed()
    assert [(i["block_id"], i["failure_kind"]) for i in run.page["image_issues"]] == [("pic", "reading_disagreement")]
    assert run.page["status"] == "needs_review"


@pytest.mark.asyncio
async def test_a_picture_with_no_lettering_is_settled_by_its_readers_without_a_page_audit(tmp_path, monkeypatch):
    # A 58 x 52 emblem in a table cell sent its page to a model audit (2026-12-24): there was "nothing to compare".
    run = Run(tmp_path, monkeypatch, [], "", ["ミ"])
    run.model.readings["poster.png"] = {"text": "A round emblem with three slanted strokes.", "kind": "visual_summary"}

    await run.review()

    assert [call[0] for call in run.model.calls] == ["transcribe_picture"]
    assert (run.page["status"], run.page["reason"]) == ("verified", "native_text_and_picture_lettering_match")
    assert run.page["picture_lettering"]["pic"]["evidence"] == "no_lettering"
    assert run.confirmed()


@pytest.mark.asyncio
async def test_lettering_another_reader_reads_on_a_picture_delivering_none_holds_that_picture(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, [], "晴空茶坊 桂花烏龍", []).review()

    assert run.model.asked("audit_page") == [] and not run.confirmed()
    assert [(i["block_id"], i["failure_kind"]) for i in run.page["image_issues"]] == [("pic", "reading_disagreement")]
    assert "晴空茶坊 桂花烏龍" in run.page["image_issues"][0]["detail"]
    assert run.blocks["b0"]["rag_eligible"] and run.blocks["b1"]["rag_eligible"]


@pytest.mark.asyncio
async def test_a_picture_with_no_lettering_that_no_other_reader_looked_at_is_not_confirmed(tmp_path, monkeypatch):
    from app.adapters import ocr as ocr_adapter

    cut = ModelOutputError("output_truncated: response exceeded the configured token limit", 8192, "length", "{")
    run = Run(tmp_path, monkeypatch, [], cut, [])
    monkeypatch.setattr(ocr_adapter, "ocr_python", lambda: None)

    await run.review()

    assert run.model.asked("audit_page") == [] and not run.confirmed()
    assert [i["failure_kind"] for i in run.page["image_issues"]] == ["unread_lettering"]


@pytest.mark.asyncio
async def test_switched_off_the_review_reads_and_audits_as_before(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, cross_reading=False)

    class Before(Readers):
        async def query(self, task, payload, image, schema):
            if task != "verify_native_reading":
                return await super().query(task, payload, image, schema)
            self.calls.append((task, payload, image))
            return {"items": [{"source_id": "image0", "kind": "transcription", "complete": True, "text": "\n".join(POSTER),
                               "observation": "Poster.", "image_type": "other", "relationships": [],
                               "relationships_complete": True}]}, 50
    run.model = Before({})
    await run.review()

    assert [call[0] for call in run.model.calls] == ["verify_native_reading", "audit_page"]
    assert not (tmp_path / "outputs/picture_corrections.json").exists()


@pytest.mark.asyncio
async def test_a_reading_cut_off_at_the_token_limit_is_not_asked_for_again(tmp_path, monkeypatch):
    # 2 of 62 readings ran to the limit after 330 and 374 s (2026-12-23); at temperature 0 a retry repeats it.
    cut = ModelOutputError("output_truncated: response exceeded the configured token limit", 8192, "length", "{")
    run = await Run(tmp_path, monkeypatch, POSTER, cut, POSTER).review()

    assert run.confirmed()  # PaddleOCR alone reads both lines alike
    assert len(run.model.asked("transcribe_picture")) == 1
    await run.review()
    assert len(run.model.asked("transcribe_picture")) == 1


@pytest.mark.asyncio
async def test_a_reading_cut_off_before_the_server_was_known_to_think_first_is_asked_for_again(tmp_path, monkeypatch):
    # A model that thinks first gets room for it only once an answer of its showed thinking; the
    # first pictures, sent four at once, are cut off without it and must not stay unread for that.
    from types import SimpleNamespace

    run = Run(tmp_path, monkeypatch, POSTER, "", [])

    class ThinksFirst(Readers):
        adapter = SimpleNamespace(thinking_room=0)

        async def query(self, task, payload, image, schema):
            if task == "transcribe_picture" and not self.adapter.thinking_room:
                self.calls.append((task, payload, image))
                self.adapter.thinking_room = 4096
                raise ModelOutputError("output_truncated: response exceeded the configured token limit", 4096, "length", "")
            return await super().query(task, payload, image, schema)
    run.model = ThinksFirst({"poster.png": {"text": "\n".join(POSTER)}})

    await run.review()

    assert len(run.model.asked("transcribe_picture")) == 2
    assert run.confirmed()


@pytest.mark.asyncio
async def test_a_second_reading_by_the_drafting_model_itself_confirms_nothing(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), [], review_vlm=VLMConfig()).review()

    assert not run.confirmed()
    assert [i["failure_kind"] for i in run.page["image_issues"]] == ["unread_lettering"]


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [{}, {"recovery_enabled": False}])
async def test_no_repair_is_tried_on_a_picture_read_this_way(tmp_path, monkeypatch, settings):
    # 29 repairs took 111 minutes and none was kept: a repaired picture had to pass a whole new audit.
    run = await Run(tmp_path, monkeypatch, [*POSTER, "雲朵水餉買二送一"], "\n".join(POSTER), [*POSTER, "雲朵水餃買三送一"],
                    **settings).review()

    assert {call[0] for call in run.model.calls} == {"transcribe_picture"}
    assert not (tmp_path / "outputs/recovery_report.json").exists()


@pytest.mark.asyncio
async def test_a_review_run_again_reads_no_picture_twice_and_changes_nothing(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, ["晴空茶坊 桂花鳥龍", "週年慶全館八折"], "\n".join(POSTER), POSTER).review()
    first = (tmp_path / "outputs/enrichments.jsonl").read_bytes()

    await run.review()

    assert len(run.model.asked("transcribe_picture")) == 1
    assert (tmp_path / "outputs/enrichments.jsonl").read_bytes() == first
    assert run.rebuilt == 1
    assert run.page["status"] == "verified"


@pytest.mark.asyncio
async def test_wording_the_document_itself_writes_is_not_corrected_away(tmp_path, monkeypatch):
    # Two readers misread a character alike only where it stands; there the document's own text decides.
    run = await Run(tmp_path, monkeypatch, ["晴空茶坊 桂花鳥龍", "週年慶全館八折"], "\n".join(POSTER), POSTER,
                    texts=[*TEXTS, "本季主打商品為桂花鳥龍。"]).review()

    assert "晴空茶坊 桂花鳥龍" in run.delivered() and run.rebuilt == 0


@pytest.mark.asyncio
async def test_a_picture_the_page_audit_was_asked_about_is_not_repaired_either(tmp_path, monkeypatch):
    # With repairs switched off the review used to audit one page at a time and repair each on the spot.
    async def repair(self, *args, **kwargs):
        raise AssertionError("a picture three readers read is not repaired")
    monkeypatch.setattr(DocumentReview, "_repair", repair)

    run = await Run(tmp_path, monkeypatch, [*POSTER, "雲朵水餉買二送一"], "\n".join(POSTER), [*POSTER, "雲朵水餃買三送一"],
                    printed=list(reversed(TEXTS)), recovery_enabled=False).review()

    assert [call[0] for call in run.model.calls] == ["transcribe_picture", "audit_page"]
    assert run.page["status"] == "needs_review"


@pytest.mark.asyncio
async def test_ocr_reads_the_pictures_while_the_review_model_is_still_reading(tmp_path, monkeypatch):
    # PaddleOCR works on this machine's CPU; started only after the other machine's readings, it adds its minutes.
    import asyncio

    from app.adapters import ocr as ocr_adapter

    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    recognised, read_ocr = asyncio.Event(), ocr_adapter.read_ocr

    async def noting(*args, **kwargs):
        recognised.set()
        return await read_ocr(*args, **kwargs)
    monkeypatch.setattr(ocr_adapter, "read_ocr", noting)

    class Waits(Readers):
        async def query(self, task, payload, image, schema):
            await asyncio.wait_for(recognised.wait(), 2)
            return await super().query(task, payload, image, schema)
    model = Waits(run.model.readings)

    await DocumentReview(config(), model, model).read_ahead(run.ir, tmp_path, source_path=run.word)

    saved = json.loads((tmp_path / "agentic/readings_ahead.json").read_text())
    assert [entry.get("text") for entry in saved["picture_lettering"].values()] == ["\n".join(POSTER)]


@pytest.mark.asyncio
async def test_the_second_reading_is_asked_for_with_the_picture_alone(tmp_path, monkeypatch):
    # No draft, caption or neighbouring text: a reader shown the draft repeats it.
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER).review()

    task, payload, images = run.model.calls[0]
    assert payload == {"sources": [{"source_id": "image0"}], "image_order": ["image0"]}
    assert [image.name for image in images] == ["poster.png"]


@pytest.mark.asyncio
async def test_a_label_the_page_prints_for_its_picture_is_the_pictures_own(tmp_path, monkeypatch):
    # A chart Word draws prints its labels in the page's text layer; no text block holds them.
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, printed=[*TEXTS, "週年慶全館八折"]).review()

    assert run.model.asked("audit_page") == []
    assert (run.page["status"], run.page["reason"]) == ("verified", "native_text_and_picture_lettering_match")


def _no_original(run):
    run.add_picture("lost", drafted=POSTER)


def _declared_gap(run):
    run.ir.get_block("pic").payload["agentic_gap"] = {"reason": "unreadable_source"}


def _not_from_word(run):
    del run.ir.get_block("pic").payload["word_source"]


@pytest.mark.asyncio
@pytest.mark.parametrize("spoil", [_declared_gap, _not_from_word])
async def test_a_page_holding_a_picture_the_program_cannot_vouch_for_gets_the_model_audit(tmp_path, monkeypatch, spoil):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    spoil(run)

    await run.review()

    assert len(run.model.asked("audit_page")) == 1


@pytest.mark.asyncio
async def test_a_picture_no_other_reader_was_given_is_held_and_its_page_is_not_audited_for_it(tmp_path, monkeypatch):
    # The file kept one chart as a metafile no picture library opens: nobody but the draft read it.
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    _no_original(run)

    await run.review()

    assert run.model.asked("audit_page") == []
    assert [(i["block_id"], i["failure_kind"]) for i in run.page["image_issues"]] == [("lost", "unread_lettering")]
    assert run.confirmed() and all(run.blocks[bid]["rag_eligible"] for bid in ("b0", "b1", "pic"))


# A picture Word keeps as a drawing: the page paints it in strokes or fragments and prints its words.

CHART = ["入會年度", "新會員人數", "續訂會員數", "2031", "1,250"]


def _drawn(run, lines=CHART):
    """One more picture, which no reader was given and whose page prints its lettering as text."""
    run.add_picture("chart", drafted=lines)


@pytest.mark.asyncio
async def test_a_picture_its_page_prints_as_text_is_confirmed_by_the_print(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, printed=[*TEXTS, *CHART])
    _drawn(run)

    await run.review()

    assert run.model.asked("audit_page") == []
    assert (run.page["status"], run.page["reason"]) == ("verified", "native_text_and_picture_lettering_match")
    assert run.page["picture_lettering"]["chart"]["evidence"] == "lettering_printed"
    assert run.blocks["chart"]["rag_eligible"]


@pytest.mark.asyncio
async def test_a_line_the_page_prints_otherwise_holds_the_drawn_picture(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, printed=[*TEXTS, *CHART])
    _drawn(run, [*CHART[:4], "1,280"])

    await run.review()

    assert [(i["block_id"], i["failure_kind"]) for i in run.page["image_issues"]] == [("chart", "reading_disagreement")]
    assert "1,280 -> 1250" in run.page["image_issues"][0]["detail"]


@pytest.mark.asyncio
async def test_words_the_page_prints_do_not_confirm_a_picture_it_paints_from_pixels(tmp_path, monkeypatch):
    # The print reads a drawing's own words. Beside a photograph it is other text, which may repeat a misreading.
    drafted = [*POSTER, "雲朵水餉買二送一"]
    run = await Run(tmp_path, monkeypatch, drafted, "\n".join(POSTER), [*POSTER, "雲朵水餃買三送一"],
                    printed=[*TEXTS, *drafted]).review()

    assert [(i["block_id"], i["failure_kind"]) for i in run.page["image_issues"]] == [("pic", "reading_disagreement")]
    assert "printed" not in run.page["picture_lettering"]["pic"]["disputed"][0]


@pytest.mark.asyncio
async def test_a_page_drawing_a_picture_in_parts_is_not_held_for_how_many_it_paints(tmp_path, monkeypatch):
    # One slide kept as an SVG was painted as 33 fragments.
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, printed=[*TEXTS, *CHART])
    _drawn(run)
    for index in range(3):
        fragment = tmp_path / f"fragment{index}.png"
        Image.new("RGB", (40 + index, 30), (10, 80 * index, 200)).save(fragment)
        with fitz.open(tmp_path / "rendered.pdf") as pdf:
            pdf[0].insert_image(fitz.Rect(400, 400 + 40 * index, 440, 430 + 40 * index), filename=str(fragment))
            pdf.saveIncr()

    await run.review()

    assert run.model.asked("audit_page") == [] and run.page["status"] == "verified"


@pytest.mark.asyncio
async def test_a_painted_picture_more_than_was_parsed_holds_the_page_where_all_its_pictures_are_painted(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    extra = tmp_path / "unparsed.png"
    Image.new("RGB", (90, 60), (200, 40, 0)).save(extra)
    with fitz.open(tmp_path / "rendered.pdf") as pdf:
        pdf[0].insert_image(fitz.Rect(400, 400, 490, 460), filename=str(extra))
        pdf.saveIncr()

    await run.review()

    assert run.model.asked("audit_page") == []
    assert (run.page["status"], run.page["reason"]) == ("needs_review", "native_text_unproven")
    assert run.page["review"]["issues"] == ["2 drawn picture(s) on the page, 1 parsed"]
    assert all(run.blocks[bid]["rag_eligible"] for bid in ("b0", "b1", "pic"))


@pytest.mark.asyncio
async def test_a_picture_no_page_render_was_matched_to_is_read_from_its_export(tmp_path, monkeypatch):
    # 5 of 69 pictures (2026-12-23) were matched to no page render; 4 of them had been exported from the Word file.
    import hashlib

    run = Run(tmp_path, monkeypatch, ["晴空茶坊 桂花鳥龍", "週年慶全館八折"], "\n".join(POSTER), POSTER)
    picture = run.originals.pop("pic")
    sha = hashlib.sha256(picture.read_bytes()).hexdigest()
    run.ir.get_block("pic").payload["word_source"]["image_sha256"] = sha
    run.exports[f"word-image-{sha}.png"] = picture
    run.model.readings[f"word-image-{sha}.png"] = run.model.readings["poster.png"]

    await run.review()

    assert "晴空茶坊 桂花烏龍" in run.delivered() and "桂花鳥龍" not in run.delivered()


@pytest.mark.asyncio
async def test_without_a_way_to_render_the_delivery_again_the_drafts_are_judged_as_written(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["晴空茶坊 桂花鳥龍", "週年慶全館八折"], "\n".join(POSTER), POSTER)
    drafts = (tmp_path / "outputs/enrichments.jsonl").read_bytes()

    _, report = await DocumentReview(config(), run.model, run.model).run(run.ir, tmp_path, source_path=run.word)

    assert (tmp_path / "outputs/enrichments.jsonl").read_bytes() == drafts
    assert not (tmp_path / "outputs/picture_corrections.json").exists()
    assert report["pages"][0]["picture_lettering"]["pic"]["status"] == "disputed"


@pytest.mark.asyncio
@pytest.mark.parametrize("server, at_once", [({"api_mode": "openai"}, 4), ({"api_mode": "ollama"}, 1)])
async def test_pictures_are_read_as_many_at_once_as_the_review_server_answers(tmp_path, monkeypatch, server, at_once):
    # Four at once took the 62 readings from an estimated 100 minutes to 26; Ollama answers one at a time.
    import asyncio

    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    for index in range(5):
        run.add_picture(f"more{index}", f"more{index}.png", POSTER)
    reading = []

    class Slow(Readers):
        peak = 0

        async def query(self, task, payload, image, schema):
            reading.append(image)
            Slow.peak = max(Slow.peak, len(reading))
            await asyncio.sleep(0.02)
            reading.pop()
            return await super().query(task, payload, image, schema)
    model = Slow(run.model.readings)
    settings = config(review_vlm=VLMConfig(model="second-reader", base_url="http://second-machine.test/v1", **server))

    await DocumentReview(settings, model, model).read_ahead(run.ir, tmp_path, source_path=run.word)

    assert len(model.asked("transcribe_picture")) == 6 and Slow.peak == at_once


@pytest.mark.asyncio
async def test_the_delivery_names_what_each_picture_was_checked_with(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER).review()

    finalize_delivery(run.output, tmp_path, run.settings)

    assert "〔圖片內容：自動辨識；文字與第二次讀圖或文字辨識相符〕" in (tmp_path / "outputs/delivery.md").read_text()


@pytest.mark.asyncio
async def test_a_picture_with_lines_only_the_draft_has_says_so(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, [*POSTER, "本活動主辦單位保留修改權利"], "\n".join(POSTER), POSTER).review()

    finalize_delivery(run.output, tmp_path, run.settings)

    assert ("〔圖片內容：自動辨識；部分文字與第二次讀圖或文字辨識相符，其餘未核對〕"
            in (tmp_path / "outputs/delivery.md").read_text())


@pytest.mark.asyncio
async def test_a_picture_its_readers_found_no_lettering_on_says_so(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, [], "", ["ミ"])
    run.model.readings["poster.png"] = {"text": "A round emblem with three slanted strokes.", "kind": "visual_summary"}
    await run.review()

    finalize_delivery(run.output, tmp_path, run.settings)

    assert "〔圖片內容：自動辨識；第二次讀圖或文字辨識也沒有讀到文字〕" in (tmp_path / "outputs/delivery.md").read_text()
    assert _evidence(tmp_path)["pic"] == "no_lettering"


@pytest.mark.asyncio
async def test_a_picture_confirmed_by_what_its_page_prints_says_so(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, printed=[*TEXTS, *CHART])
    _drawn(run)
    await run.review()

    finalize_delivery(run.output, tmp_path, run.settings)

    assert "〔圖片內容：自動辨識；文字與原檔頁面印出的文字相符〕" in (tmp_path / "outputs/delivery.md").read_text()
    assert _evidence(tmp_path)["chart"] == "lettering_printed"


@pytest.mark.asyncio
async def test_word_text_on_a_page_held_for_a_line_nobody_parsed_is_still_source_text(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER,
                    printed=[*TEXTS, "活動期間：三月一日至三月七日"]).review()

    finalize_delivery(run.output, tmp_path, run.settings)

    assert _evidence(tmp_path) == {"b0": "source_text", "b1": "source_text", "pic": "lettering_match"}


@pytest.mark.asyncio
async def test_a_held_picture_ships_only_what_was_read_off_it_marked_unverified(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, [*POSTER, "雲朵水餉買二送一"], "\n".join(POSTER), [*POSTER, "雲朵水餃買三送一"]).review()

    finalize_delivery(run.output, tmp_path, run.settings)

    copy = (tmp_path / "outputs/delivery.md").read_text()
    assert "〔圖片內容：自動辨識，未核對〕" in copy and "雲朵水餉買二送一" in copy
    assert "本季於三家門市舉辦週年慶活動。" in copy and "〔內容未確認" not in copy


# --- reading while the drafts are written ---
# The drafts take one machine 25 minutes; the 62 second readings take the other 26 (2026-12-23).

@pytest.mark.asyncio
async def test_pictures_read_while_the_drafts_are_written_are_not_read_again_by_the_review(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    settings = config()
    (tmp_path / "outputs/enrichments.jsonl").rename(tmp_path / "drafts-not-written-yet")

    await DocumentReview(settings, run.model, run.model).read_ahead(run.ir, tmp_path, source_path=run.word)

    assert [call[0] for call in run.model.calls] == ["transcribe_picture"]
    (tmp_path / "drafts-not-written-yet").rename(tmp_path / "outputs/enrichments.jsonl")
    run.settings = settings
    await run.review()
    assert [call[0] for call in run.model.calls] == ["transcribe_picture"]
    assert (run.page["status"], run.page["reason"]) == ("verified", "native_text_and_picture_lettering_match")


@pytest.mark.asyncio
async def test_what_was_read_ahead_for_another_review_model_is_not_used(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)

    await DocumentReview(config(), run.model, run.model).read_ahead(run.ir, tmp_path, source_path=run.word)
    run.settings = config(review_vlm=VLMConfig(model="third-reader"))
    await run.review()

    assert [call[0] for call in run.model.calls] == ["transcribe_picture", "transcribe_picture"]


@pytest.mark.asyncio
async def test_what_an_older_review_version_read_ahead_is_not_used(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    settings = config()
    await DocumentReview(settings, run.model, run.model).read_ahead(run.ir, tmp_path, source_path=run.word)
    saved = json.loads((tmp_path / "agentic/readings_ahead.json").read_text())
    (tmp_path / "agentic/readings_ahead.json").write_text(json.dumps({**saved, "version": "an-older-review"}))

    run.settings = settings
    await run.review()

    assert [call[0] for call in run.model.calls] == ["transcribe_picture", "transcribe_picture"]


@pytest.mark.asyncio
async def test_a_reading_the_review_already_holds_is_not_replaced_by_one_read_ahead_later(tmp_path, monkeypatch):
    # Its pages were judged on that reading; another one under them would leave the record contradicting itself.
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER).review()
    state = json.loads((tmp_path / "agentic/review_state.json").read_text())
    (key, held), = state["picture_lettering"].items()
    (tmp_path / "agentic/readings_ahead.json").write_text(json.dumps({
        "version": state["version"], "usage": {}, "ocr_lines": {},
        "picture_lettering": {key: {**held, "text": "另一次讀到的字"}}}, ensure_ascii=False))

    await run.review()

    assert json.loads((tmp_path / "agentic/review_state.json").read_text())["picture_lettering"][key] == held


@pytest.mark.asyncio
async def test_the_review_report_counts_what_was_read_ahead_and_what_was_corrected(tmp_path, monkeypatch):
    # The readings made beside the drafts are review work: left out, the report understates what the review cost.
    run = Run(tmp_path, monkeypatch, ["晴空茶坊 桂花鳥龍", "週年慶全館八折"], "\n".join(POSTER), POSTER)
    settings = config()
    await DocumentReview(settings, run.model, run.model).read_ahead(run.ir, tmp_path, source_path=run.word)

    run.settings = settings
    await run.review()

    report = json.loads((tmp_path / "outputs/agentic_report.json").read_text())
    assert (report["read_ahead"]["model_calls"], report["read_ahead"]["pictures_read"]) == (1, 1)
    assert report["picture_corrections"]["corrections"] == 1
    assert (run.report["read_ahead"], run.report["picture_corrections"]) == (report["read_ahead"], report["picture_corrections"])


@pytest.mark.asyncio
async def test_a_review_model_on_the_drafting_server_is_not_asked_while_the_drafts_are_written(tmp_path, monkeypatch):
    # One Ollama server answers one request at a time: reading ahead there would only slow the drafts.
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)
    shared = config(review_vlm=VLMConfig(model="second-reader", base_url=VLMConfig().base_url))

    await DocumentReview(shared, run.model, run.model).read_ahead(run.ir, tmp_path, source_path=run.word)

    assert run.model.calls == []
    saved = json.loads((tmp_path / "agentic/readings_ahead.json").read_text())
    assert [entry["lines"] for entry in saved["ocr_lines"].values()] == [POSTER]  # PaddleOCR needs no server


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [{"cross_reading": False}, {"mode": "shadow"}, {"mode": "off"}])
async def test_nothing_is_read_ahead_for_a_review_that_will_not_use_it(tmp_path, monkeypatch, settings):
    run = Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER)

    await DocumentReview(config(**settings), run.model, run.model).read_ahead(run.ir, tmp_path, source_path=run.word)

    assert run.model.calls == [] and not (tmp_path / "agentic/readings_ahead.json").exists()
    assert run.prepared == 0  # nor is the Word file converted beside the drafts for nothing


@pytest.mark.asyncio
async def test_nothing_is_read_ahead_for_a_pdf(tmp_path, monkeypatch):
    from tests.test_document_review import fixture

    ir, source = fixture(tmp_path)
    model = Readers({})
    rendered = []

    async def prepare(inventory, **kwargs):
        rendered.append(inventory)
    monkeypatch.setattr(SourceInventory, "prepare", prepare)

    await DocumentReview(config(), model, model).read_ahead(ir, tmp_path, source_path=source)

    assert model.calls == [] and not (tmp_path / "agentic/readings_ahead.json").exists()
    assert rendered == []  # its pages are not rendered beside the drafts either


def _evidence(root):
    report = json.loads((root / "outputs/processing_report.json").read_text())
    return {block["block_id"]: block["evidence"] for block in report["blocks"]}


@pytest.mark.asyncio
async def test_the_report_names_the_evidence_behind_every_block_of_such_a_page(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER).review()

    finalize_delivery(run.output, tmp_path, run.settings)

    assert _evidence(tmp_path) == {"b0": "source_text", "b1": "source_text", "pic": "lettering_match"}


@pytest.mark.asyncio
async def test_word_text_beside_a_held_picture_is_still_source_text(tmp_path, monkeypatch):
    run = await Run(tmp_path, monkeypatch, [*POSTER, "雲朵水餉買二送一"], "\n".join(POSTER), [*POSTER, "雲朵水餃買三送一"]).review()

    finalize_delivery(run.output, tmp_path, run.settings)

    assert _evidence(tmp_path) == {"b0": "source_text", "b1": "source_text", "pic": None}


def test_cross_reading_is_on_for_new_runs_and_is_part_of_what_a_saved_review_was_made_with():
    from app.pipeline.document_review import review_limits_identity

    assert AgenticConfig().cross_reading
    assert review_limits_identity(AgenticConfig()) != review_limits_identity(AgenticConfig(cross_reading=False))



# --- the request for a second reading ---

def _reading_server(tmp_path, mode, refuse=False):
    """A review model whose server records what each request carried; ``refuse``: it rejects a reasoning effort."""
    from types import SimpleNamespace as NS

    from app.adapters.vlm import VLMAdapter
    from app.pipeline.agentic import RegionModel

    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.png")
    adapter, asked = VLMAdapter(VLMConfig(api_mode=mode)), []
    answer = json.dumps({"items": [{"source_id": "image0", "text": "晴空茶坊", "complete": True, "observation": "Label."}]})

    async def create(**kwargs):
        asked.append(kwargs.get("extra_body"))
        if refuse and "extra_body" in kwargs:
            raise RuntimeError("unknown field: reasoning_effort")
        message = NS(content=answer, reasoning_content=None, model_extra={})
        return NS(choices=[NS(message=message, finish_reason="stop")], usage=NS(total_tokens=1))

    adapter.client = NS(chat=NS(completions=NS(create=create)))
    return RegionModel(adapter, 4096), asked


def _read(model, tmp_path, task="transcribe_picture"):
    import asyncio

    from app.pipeline.recovery_models import NativeReading
    return asyncio.run(model.query(task, {"sources": [{"source_id": "image0"}]}, [tmp_path / "a.png"], NativeReading))


def test_a_picture_is_transcribed_with_little_deliberation(tmp_path):
    from app.config import VLMApiMode

    model, asked = _reading_server(tmp_path, VLMApiMode.OPENAI)

    value, _ = _read(model, tmp_path)

    assert value["items"][0]["text"] == "晴空茶坊"
    assert asked == [{"reasoning_effort": "low"}]


def test_other_review_requests_keep_the_servers_own_setting(tmp_path):
    from app.config import VLMApiMode

    model, asked = _reading_server(tmp_path, VLMApiMode.OPENAI)

    _read(model, tmp_path, task="verify_native_reading")

    assert asked == [None]


def test_on_ollama_a_transcription_is_asked_for_without_thinking_like_every_review_request(tmp_path):
    from app.config import VLMApiMode

    model, asked = _reading_server(tmp_path, VLMApiMode.OLLAMA)

    _read(model, tmp_path)

    assert asked == [{"reasoning_effort": "none"}]


def test_a_server_refusing_the_setting_is_asked_again_without_it_and_not_offered_it_again(tmp_path):
    from app.config import VLMApiMode

    model, asked = _reading_server(tmp_path, VLMApiMode.OPENAI, refuse=True)

    first, _ = _read(model, tmp_path)
    _read(model, tmp_path)

    assert first["items"][0]["text"] == "晴空茶坊"
    assert asked == [{"reasoning_effort": "low"}, None, None]


def test_a_request_that_fails_for_another_reason_is_not_repeated(tmp_path):
    from types import SimpleNamespace as NS

    from app.config import VLMApiMode

    model, asked = _reading_server(tmp_path, VLMApiMode.OPENAI)

    async def down(**kwargs):
        asked.append(kwargs.get("extra_body"))
        raise RuntimeError("connection refused")
    model.adapter.client = NS(chat=NS(completions=NS(create=down)))

    with pytest.raises(RuntimeError, match="connection refused"):
        _read(model, tmp_path)
    assert len(asked) == 1


# --- the pipeline: reading starts with the drafts and is collected before the review ---

def _pipeline(tmp_path, monkeypatch, read_ahead, drafts=None):
    """An orchestrator whose enrich stage and review are stand-ins; returns it with a run context."""
    import asyncio
    from types import SimpleNamespace as NS

    from app.core import orchestrator as module
    from tests.test_document_review import fixture

    class Drafts:
        def __init__(self, db, config):
            pass

        async def run(self, **kwargs):
            if drafts:
                await drafts()
            return NS(success=True, stats={"enriched": 1}, error=None)

    class Review:
        def __init__(self, config):
            pass

        async def read_ahead(self, ir, run_path):
            await read_ahead()

    monkeypatch.setattr(module, "EnrichStage", Drafts)
    monkeypatch.setattr(module, "DocumentReview", Review)
    ir, _ = fixture(tmp_path)
    context = module.PipelineContext(doc_id="d", run_id="r", config=config(), run_path=tmp_path, document_ir=ir)
    return module.PipelineOrchestrator(db=object()), context, asyncio


@pytest.mark.asyncio
async def test_the_pictures_are_read_while_the_drafts_are_written(tmp_path, monkeypatch):
    import asyncio

    order, reading = [], asyncio.Event()

    async def read_ahead():
        order.append("reading began")
        reading.set()
        await asyncio.sleep(0.01)
        order.append("reading done")

    async def drafts():
        await reading.wait()  # hangs for good unless the reading runs beside the drafts
        order.append("drafts done")

    orchestrator, context, _ = _pipeline(tmp_path, monkeypatch, read_ahead, drafts)

    await asyncio.wait_for(orchestrator._run_enrich(context, use_cache=True), 5)
    assert order == ["reading began", "drafts done"]
    await orchestrator._finish_reading_ahead(context)
    assert order == ["reading began", "drafts done", "reading done"]


@pytest.mark.asyncio
async def test_a_reading_that_fails_ahead_does_not_fail_the_run(tmp_path, monkeypatch):
    async def read_ahead():
        raise RuntimeError("the review server is down")

    orchestrator, context, _ = _pipeline(tmp_path, monkeypatch, read_ahead)

    assert await orchestrator._run_enrich(context, use_cache=True) == {"enriched": 1}
    await orchestrator._finish_reading_ahead(context)


@pytest.mark.asyncio
async def test_a_run_that_ends_early_leaves_no_picture_reading_behind(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace as NS

    from app.config import settings as app_settings
    from app.core.orchestrator import PipelineOrchestrator, PipelineResult
    from app.models.entities import RunStatus

    monkeypatch.setattr(app_settings, "workspace_path", tmp_path)
    seen = {}

    async def stages(run, ctx, on_stage_complete, on_stage_start):
        ctx.reading_ahead = seen["task"] = asyncio.create_task(asyncio.sleep(999))
        return PipelineResult(success=False, run_id=ctx.run_id, doc_id=ctx.doc_id, final_status=RunStatus.FAILED)

    class Runs:
        async def get(self, run_id):
            return NS(run_id=run_id, doc_id="d", config={}, force_stages=None, use_cache=True)

        async def update_status(self, run_id, status):
            pass

    class Docs:
        async def get(self, doc_id):
            return NS(doc_id=doc_id, source_path="x.docx", ext=".docx", sha256="x", size_bytes=1)

    orchestrator = PipelineOrchestrator(db=object())
    orchestrator.run_repo, orchestrator.doc_repo, orchestrator._run_stages = Runs(), Docs(), stages

    await orchestrator.execute("r")

    assert seen["task"].cancelled()


def _report_with_a_drawn_chart(tmp_path, monkeypatch, second_page):
    """Two pages; between a paragraph of the first and one of the second, a picture no page render matched."""
    from app.adapters import ocr as ocr_adapter

    texts = ["一、會員分析", "下圖為歷年會員統計。", "二、結論"]
    ir, word = _word_fixture(tmp_path, monkeypatch, [texts[:2], [*second_page, texts[2]]], texts)
    ir.blocks[2].reading_order = 3
    ir.blocks.insert(2, Block(block_id="chart", type=BlockType.IMAGE, page_idx=0, reading_order=2, payload={
        "img_path": "images/chart.png", "caption": "", "word_source": {"source": "native_docx", "block_index": 2}}))
    (tmp_path / "outputs/enrichments.jsonl").write_text(json.dumps({
        "block_id": "chart", "kind": "figure_description", "input": {}, "output": {
            "semantic_caption": CAPTION, "image_type": "chart", "structured_content": "", "all_text": CHART,
            "facts": [], "keywords": []}}, ensure_ascii=False) + "\n")
    package(tmp_path, ir)
    monkeypatch.setattr(ocr_adapter, "ocr_python", lambda: None)
    return ir, word


@pytest.mark.asyncio
async def test_a_drawn_picture_without_a_page_is_put_on_the_page_that_prints_its_lettering(tmp_path, monkeypatch):
    # Four pictures of a 61-page report had no page: a chart kept as a metafile and three slides kept as SVG.
    ir, word = _report_with_a_drawn_chart(tmp_path, monkeypatch, CHART)
    model = Readers({})

    _, report = await DocumentReview(config(), model, model).run(ir, tmp_path, source_path=word)

    blocks = {b["block_id"]: b for b in report["blocks"]}
    assert blocks["chart"]["source_pages"] == [1] and blocks["chart"]["rag_eligible"]
    assert model.calls == []
    assert [(p["status"], p["reason"]) for p in report["pages"]] == [
        ("verified", "native_word_text_layer_match"), ("verified", "native_text_and_picture_lettering_match")]
    recorded = json.loads(next((tmp_path / "agentic/evidence").glob("review-*/word-page-mapping.json")).read_text())
    assert recorded["blocks"]["chart"]["method"] == "printed_lettering"
    assert recorded["blocks"]["chart"]["page_interval"] == [0, 1]


@pytest.mark.asyncio
async def test_a_picture_no_page_prints_stays_without_a_page(tmp_path, monkeypatch):
    ir, word = _report_with_a_drawn_chart(tmp_path, monkeypatch, [])
    model = Readers({})

    _, report = await DocumentReview(config(), model, model).run(ir, tmp_path, source_path=word)

    blocks = {b["block_id"]: b for b in report["blocks"]}
    assert blocks["chart"]["source_pages"] == [] and blocks["chart"]["reason"] == "unmapped_source_block"
    assert model.calls == []
