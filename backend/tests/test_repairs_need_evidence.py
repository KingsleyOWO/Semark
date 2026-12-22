"""A repair starts only where something other than the drafting model says what is wrong (decided 2026-12-22).

Replay of 16 stored runs (v20.1-v20.18): repairs took 968 minutes. 87 full re-reads of pictures took
398 of them; 25 were kept and none delivered a line OCR reads that the draft had missed, while four
replaced a correct shop name with an "unreadable" marker. 99 regional page readings (163 minutes)
and 21 source look-ups were never kept once, and asking a model which tool to use next took 97.
"""
from unittest.mock import AsyncMock

import fitz
import pytest
from test_document_recovery import RecoveryModel, cfg, setup
from test_effective_repairs import INVENTED, MISREAD, AuditingModel, _picture_run, _record

from app.models.document_ir import Block, BlockType
from app.pipeline.repair_evidence import (
    lost_wording,
    settled_against_delivery,
    undelivered_page_lines,
)


def _reading(text):
    return {"picture": {"source_id": "image0", "text": text, "complete": True, "observation": "Slide.",
                        "image_type": "document", "relationships": [], "relationships_complete": True}}


def test_wording_counts_only_where_ocr_backs_another_look_against_the_delivery():
    delivered = "值得信賴的態度★2\n友善的"
    # The review's reading and OCR agree on a word the delivery has differently.
    assert settled_against_delivery("值得信任的態度★2\n友善的", [], delivered, ["值得信任的態度★2", "友善的"])
    # OCR backs the delivery, reads neither, or was not available: which reading is right stays open.
    assert not settled_against_delivery("值得信任的態度★2", [], delivered, ["值得信賴的態度★2"])
    assert not settled_against_delivery("值得信任的態度★2", [], delivered, ["友善的"])
    assert not settled_against_delivery("值得信任的態度★2", [], delivered, None)
    # OCR alone is no second look: its own misreadings would start most repairs.
    assert not settled_against_delivery("", [], delivered, ["值得信任的態度★2"])
    # The reading runs the labels of one list together and OCR wraps the label.
    assert settled_against_delivery("品牌信賴：專業×5、友善的、值得信任的態度×2", [], delivered,
                                    ["值得信任的", "態度★2"]) == ["值得信任的"]
    # A line both read and the delivery lacks, and wording a remark quotes that OCR reads.
    assert settled_against_delivery("專業服務五顆星", [], delivered, ["專業服務五顆星"])
    assert settled_against_delivery("", ["交付遺漏「專業服務五顆星」。"], delivered, ["專業服務五顆星"])
    assert not settled_against_delivery("", ["「友善的」位於左側。"], delivered, ["友善的"])


def test_a_pages_own_text_is_evidence_but_running_heads_page_numbers_and_scans_are_not(tmp_path):
    path = tmp_path / "source.pdf"
    with fitz.open() as pdf:
        for index in range(4):
            page = pdf.new_page()
            page.insert_text((60, 30), "Annual report of Lumio")
            page.insert_text((60, 90), f"Paragraph number {index} of the text.")
            page.insert_text((300, 800), str(1000 + index))
        scan = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 80))
        page = pdf.new_page()
        page.insert_image(page.rect, pixmap=scan)
        page.insert_text((60, 90), "Text layer an old OCR left behind.", render_mode=3)
        pdf.save(path)
    assert undelivered_page_lines(path, 1, "Paragraph number 0 of the text.") == ["Paragraph number 1 of the text."]
    assert undelivered_page_lines(path, 1, "**Paragraph** number 1\nof the text") == []
    assert undelivered_page_lines(path, 4, "") == []


def test_wording_a_witness_reads_may_not_disappear_in_a_repair():
    lines = ["晴諾米拼圖", "營業時間 10:00", "ab"]
    assert lost_wording(lines, "晴諾米拼圖\nab", "〔無法可靠辨識〕") == ["晴諾米拼圖"]
    assert lost_wording(lines, "晴諾米拼圖", "店名：晴諾米拼圖") == []


@pytest.mark.asyncio
async def test_a_picture_nothing_independent_faults_is_left_labelled_without_a_model_call(tmp_path, monkeypatch):
    model = AuditingModel(edits=[{"op": "delete", "quote": "與橡皮", "reason": "No eraser in the photo."}])
    record = _record(INVENTED)
    record["word_image_readings"] = _reading("Application")
    ir, owner, runner = await _picture_run(tmp_path, model, record, monkeypatch)
    owner.limits.repair_needs_evidence = True
    before = (tmp_path / "outputs/documents/main.md").read_bytes()
    result = await runner.run(ir)

    issue = runner.state["issues"]["image:picture"]
    assert issue["status"] == "deferred" and issue["reason"].startswith("no_independent_evidence")
    assert model.tasks == [] and runner.state["steps"] == []
    assert result.to_dict() == ir.to_dict()
    assert (tmp_path / "outputs/documents/main.md").read_bytes() == before
    assert runner.state["stop_reason"] == "completed"


@pytest.mark.asyncio
async def test_a_correction_ocr_confirms_is_applied_without_asking_a_model_which_tool_to_use(tmp_path, monkeypatch):
    model = AuditingModel()
    ir, owner, runner = await _picture_run(tmp_path, model, _record(MISREAD), monkeypatch, actions=1,
                                           description="頁面展示名片、信封與筆等品牌物件。")
    owner.limits.repair_needs_evidence = True
    result = await runner.run(ir)

    step = next(s for s in runner.state["steps"] if s["issue_id"] == "image:picture")
    assert (step.get("method"), step["status"]) == ("review_correction", "applied")
    assert "recovery_plan" not in model.tasks
    delivered = "\n".join(b.payload["text"] for b in result.blocks if b.payload.get("agentic_image_origin") == "picture")
    assert "LUMIO Brand Guidelines | 07" in delivered


@pytest.mark.asyncio
async def test_a_method_without_evidence_is_passed_over_for_one_that_has_it(tmp_path, monkeypatch):
    # The remark spells out a correction OCR does not confirm; the footer the review and OCR read
    # differently from the delivery still earns the edit.
    model = AuditingModel(edits=[{"op": "replace", "quote": "LUMIO Brand Guidelines | 87",
                                  "replacement": "LUMIO Brand Guidelines | 07", "reason": "OCR reads 07."}])
    record = _record("The heading 'Application' should be 'Applications'.")
    record["word_image_readings"] = _reading("Application\nLUMIO Brand Guidelines | 07")
    ir, owner, runner = await _picture_run(tmp_path, model, record, monkeypatch, actions=1,
                                           description="頁面展示名片與信封。")
    owner.limits.repair_needs_evidence = True
    await runner.run(ir)

    steps = [(s.get("method"), s["status"]) for s in runner.state["steps"] if s["issue_id"] == "image:picture"]
    assert steps == [("targeted_edit", "applied")]


@pytest.mark.asyncio
async def test_a_confirmed_correction_an_older_fault_blocks_gets_its_next_method(tmp_path, monkeypatch):
    # The wording the remark quotes and OCR reads is still missing after the refused correction. Its page's
    # own problem names the same picture and does not take a turn on it.
    model = AuditingModel(edits=[{"op": "delete", "quote": "與橡皮", "reason": "No eraser in the photo."}])
    ir, owner, runner = await _picture_run(tmp_path, model, _record(MISREAD, INVENTED), monkeypatch)
    owner.limits.repair_needs_evidence = True
    result = await runner.run(ir)

    steps = [(s["issue_id"], s.get("method"), s["status"]) for s in runner.state["steps"]]
    assert steps == [("image:picture", "review_correction", "rejected"), ("image:picture", "targeted_edit", "applied")]
    delivered = "\n".join(b.payload["text"] for b in result.blocks if b.payload.get("agentic_image_origin") == "picture")
    assert "LUMIO Brand Guidelines | 07" in delivered and "橡皮" not in delivered


@pytest.mark.asyncio
async def test_a_repair_that_loses_a_line_ocr_reads_is_refused(tmp_path, monkeypatch):
    model = AuditingModel()
    ir, owner, runner = await _picture_run(tmp_path, model, _record(MISREAD), monkeypatch, actions=1,
                                           description="頁面展示名片與信封。")
    owner.limits.repair_needs_evidence = True
    repair = runner.repair_image

    async def dropping(*args):
        candidate, pages = await repair(*args)
        for block in candidate.blocks:
            if block.payload.get("agentic_image_origin") == "picture":
                block.payload["text"] = block.payload["text"].replace("Application", "")
        return candidate, pages
    runner.repair_image = dropping
    result = await runner.run(ir)

    step = next(s for s in runner.state["steps"] if s["issue_id"] == "image:picture")
    assert step["status"] == "rejected" and "repair_lost_source_wording" in step["result"]
    assert result.to_dict() == ir.to_dict()


@pytest.mark.asyncio
async def test_a_page_is_reread_only_when_its_own_text_is_missing_from_the_delivery(tmp_path):
    model = RecoveryModel()
    ir, owner, runner = await setup(tmp_path, model, cfg(repair_needs_evidence=True))
    runner.read_source = AsyncMock(side_effect=ValueError("not read in this test"))
    runner.reparse_pdf = AsyncMock(side_effect=ValueError("not parsed in this test"))
    await runner.run(ir)
    assert runner.state["issues"]["page:0"]["status"] == "deferred"
    assert runner.state["steps"] == [] and model.tasks == []

    # The same page with its text missing from the delivery: its text layer first, a fresh parse next.
    (tmp_path / "short").mkdir()
    ir, owner, runner = await setup(tmp_path / "short", model, cfg(repair_needs_evidence=True))
    ir.blocks[0].payload["text"] = "Something else."
    await runner.rebuild(ir)
    runner.read_source = AsyncMock(side_effect=ValueError("not read in this test"))
    runner.reparse_pdf = AsyncMock(side_effect=ValueError("not parsed in this test"))
    await runner.run(ir)
    assert [s["action"] for s in runner.state["steps"]] == ["read_source", "reparse_pdf"]
    assert model.tasks == []


@pytest.mark.asyncio
async def test_a_block_no_page_matches_is_not_searched_for_by_a_model(tmp_path):
    model = RecoveryModel(action="resolve_source")
    ir, owner, runner = await setup(tmp_path, model, cfg(repair_needs_evidence=True))
    owner.state["pages"]["0"]["status"] = "verified"
    ir.blocks.append(Block(block_id="loose", type=BlockType.TEXT, page_idx=0, reading_order=1,
                           payload={"text": "A block no page matches."}))
    await runner.run(ir)
    assert runner.state["issues"]["block:loose"]["status"] == "deferred"
    assert model.tasks == []


def test_new_runs_repair_on_evidence():
    from app.config import AgenticConfig
    assert AgenticConfig().repair_needs_evidence is True
