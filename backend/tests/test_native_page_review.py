"""Source review certifies plain native-Word pages from the text layer, without a model call.

The model audit still decides every page the text layer cannot prove.
"""

import json
from unittest.mock import AsyncMock

import fitz
import pytest

from app.models.document_ir import Block, BlockType, DocumentIR, EngineInfo, PageInfo, SourceInfo
from app.pipeline.document_review import DocumentReview
from app.pipeline.final_delivery import finalize_delivery
from app.pipeline.stages.parse import ParseStage
from tests.test_document_review import AuditModel, config, write_delivery


def _word_fixture(tmp_path, monkeypatch, printed_pages, texts):
    pdf_path = tmp_path / "rendered.pdf"
    with fitz.open() as pdf:
        for lines in printed_pages:
            page = pdf.new_page()
            for row, line in enumerate(lines):
                page.insert_text((60, 60 + 24 * row), line, fontname="china-t", fontsize=11)
        pdf.save(pdf_path)
    word = tmp_path / "report.docx"
    word.write_bytes(b"word conversion fixture")
    monkeypatch.setattr(ParseStage, "_convert_office_to_pdf", AsyncMock(return_value=(pdf_path, None)))
    ir = DocumentIR(
        doc_id="doc", run_id="run", page_kind="logical",
        source=SourceInfo(path=str(word), ext="docx", sha256="word", size_bytes=1),
        engine=EngineInfo(name="native_docx", backend="pipeline", method="auto"),
        pages=[PageInfo(page_idx=0)],
        blocks=[Block(block_id=f"b{i}", type=BlockType.TEXT, page_idx=0, reading_order=i,
                      payload={"text": text, "word_source": {"source": "native_docx", "block_index": i}})
                for i, text in enumerate(texts)],
    )
    write_delivery(tmp_path, ir)
    return ir, word


@pytest.mark.asyncio
async def test_native_word_pages_are_verified_without_a_model_call(tmp_path, monkeypatch):
    ir, word = _word_fixture(tmp_path, monkeypatch, [["一、計畫摘要", "本計畫協助企業建立品牌識別。"],
                                                     ["二、執行成果", "完成品牌手冊與官網改版。"]],
                             ["一、計畫摘要", "本計畫協助企業建立品牌識別。", "二、執行成果", "完成品牌手冊與官網改版。"])
    model = AuditModel()

    output, report = await DocumentReview(config(), model, model).run(ir, tmp_path, source_path=word)

    assert model.calls == []
    assert report["summary"]["verified_pages"] == 2
    assert report["summary"]["verified_blocks"] == 4
    assert {p["reason"] for p in report["pages"]} == {"native_word_text_layer_match"}
    evidence = [i for p in report["pages"] for i in p["images"] if i["label"].startswith("Word-rendered PDF text")]
    assert len(evidence) == 2
    assert json.loads((tmp_path / evidence[0]["path"]).read_text())["method"] == "native_word_text_layer"
    assert finalize_delivery(output, tmp_path, config())["auto_rag_ready"]


@pytest.mark.asyncio
async def test_a_line_nobody_parsed_holds_its_page_without_a_model_call_and_keeps_the_text_it_proves(tmp_path, monkeypatch):
    ir, word = _word_fixture(tmp_path, monkeypatch, [["結案報告書", "合約編號：示範001"], ["二、執行成果"]],
                             ["結案報告書", "二、執行成果"])
    model = AuditModel()

    _, report = await DocumentReview(config(), model, model).run(ir, tmp_path, source_path=word)

    assert model.calls == []
    pages = {p["page_idx"]: p for p in report["pages"]}
    assert (pages[0]["status"], pages[0]["reason"]) == ("needs_review", "native_text_unproven")
    assert pages[0]["review"]["issues"] == ["printed line not in the parse: 合約編號示範001"]
    assert pages[1]["reason"] == "native_word_text_layer_match"
    assert all(b["rag_eligible"] for b in report["blocks"])


@pytest.mark.asyncio
async def test_without_three_readers_a_page_the_text_layer_cannot_prove_still_gets_the_model_audit(tmp_path, monkeypatch):
    ir, word = _word_fixture(tmp_path, monkeypatch, [["結案報告書", "合約編號：示範001"], ["二、執行成果"]],
                             ["結案報告書", "二、執行成果"])
    model = AuditModel()

    _, report = await DocumentReview(config(cross_reading=False), model, model).run(ir, tmp_path, source_path=word)

    assert [call[1]["page_idx"] for call in model.calls] == [0]
    pages = {p["page_idx"]: p for p in report["pages"]}
    assert pages[1]["reason"] == "native_word_text_layer_match"
    assert pages[0]["reason"] == "source_and_delivery_checked"


@pytest.mark.asyncio
async def test_a_page_holding_only_the_end_of_the_paragraph_before_it_is_verified_without_a_model_call(tmp_path, monkeypatch):
    # One page of a 61-page report printed nothing but the last words of the table row above it.
    long = "本方案提供年繳與月繳兩種選擇，年繳方案享有專屬折扣並可隨時調整配送週期與品項內容（續約率八成）"
    ir, word = _word_fixture(tmp_path, monkeypatch, [["方案說明", long[:-7]], [long[-7:]], ["下一章"]],
                             ["方案說明", long, "下一章"])
    model = AuditModel()

    _, report = await DocumentReview(config(), model, model).run(ir, tmp_path, source_path=word)

    assert model.calls == []
    assert [(p["status"], p["reason"]) for p in report["pages"]] == [("verified", "native_word_text_layer_match")] * 3
    assert report["pages"][1]["block_ids"] == [] and report["summary"]["verified_blocks"] == 3


@pytest.mark.asyncio
async def test_a_page_with_no_block_printing_a_line_nobody_parsed_is_held_without_a_model_call(tmp_path, monkeypatch):
    ir, word = _word_fixture(tmp_path, monkeypatch, [["方案說明"], ["孤立的一行文字"], ["下一章"]], ["方案說明", "下一章"])
    model = AuditModel()

    _, report = await DocumentReview(config(), model, model).run(ir, tmp_path, source_path=word)

    assert model.calls == []
    assert (report["pages"][1]["status"], report["pages"][1]["reason"]) == ("needs_review", "native_text_unproven")
    assert report["pages"][1]["review"]["issues"] == ["printed line not in the parse: 孤立的一行文字"]


@pytest.mark.asyncio
async def test_review_switched_off_certifies_nothing(tmp_path, monkeypatch):
    ir, word = _word_fixture(tmp_path, monkeypatch, [["一、計畫摘要"]], ["一、計畫摘要"])
    model = AuditModel()

    _, report = await DocumentReview(config(mode="off"), model, model).run(ir, tmp_path, source_path=word)

    assert report["summary"]["verified_pages"] == 0


@pytest.mark.asyncio
async def test_text_on_a_picture_page_is_certified_when_the_picture_review_fails(tmp_path, monkeypatch):
    # Validation p25: one picture's reading hit two format errors, the page audit never
    # ran, and the page's 19 native paragraphs were left out of RAG with it.
    from PIL import Image

    from app.pipeline.review_sources import SourceInventory

    ir, word = _word_fixture(tmp_path, monkeypatch, [["一、計畫摘要", "本計畫協助企業建立品牌識別。"]],
                             ["一、計畫摘要", "本計畫協助企業建立品牌識別。"])
    picture = tmp_path / "logo.png"
    Image.new("RGB", (120, 80), "yellow").save(picture)
    rendered = tmp_path / "rendered.pdf"
    with fitz.open(rendered) as pdf:
        pdf[0].insert_image(fitz.Rect(60, 200, 180, 280), filename=str(picture))
        pdf.saveIncr()
    ir.blocks.append(Block(block_id="pic", type=BlockType.IMAGE, page_idx=0, reading_order=2,
                           payload={"img_path": str(picture), "caption_context": "",
                                    "word_source": {"source": "native_docx", "block_index": 2}}))
    write_delivery(tmp_path, ir)
    prepare = SourceInventory.prepare

    async def with_picture(self, **kwargs):
        await prepare(self, **kwargs)
        self.mapping["pic"] = [0]
    monkeypatch.setattr(SourceInventory, "prepare", with_picture)

    class FailingModel(AuditModel):
        async def query(self, task, payload, image, schema):
            self.calls.append((task, payload, image))
            raise ValueError("1 validation error for PageReview")

    model = FailingModel()
    # Without three readers: with them the page is judged by a program and no model is asked at all.
    output, report = await DocumentReview(config(cross_reading=False), model, model).run(ir, tmp_path, source_path=word)

    page = report["pages"][0]
    assert page["status"] == "needs_review"
    # The page keeps its needs_review status (and so does each block's coverage
    # status); only text the text layer proved becomes usable for RAG.
    blocks = {b["block_id"]: b for b in report["blocks"]}
    assert blocks["b0"]["rag_eligible"] and blocks["b1"]["rag_eligible"]
    assert not blocks["pic"]["rag_eligible"]
    finalize_delivery(output, tmp_path, config())
    chunks = [json.loads(line) for line in (tmp_path / "outputs/rag_chunks.jsonl").read_text().splitlines()]
    assert {"b0", "b1"} <= {bid for c in chunks for bid in c["block_ids"]}
