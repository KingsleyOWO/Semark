"""Lettering nobody read a second time is not confirmed, and OCR has a say before a picture passes.

Rerun 2026-12-22: 9 of 30 pictures passed with misread words. In 4 the blind reading had
answered "small print illegible" with no text at all, which counted as a soft remark; in 5 it
repeated the draft's misreading, and OCR was only asked when the two disagreed.
"""
import json
from types import SimpleNamespace

import pytest
from test_document_review import config
from test_line_adjudication import _picture_page

from app.pipeline.document_review import DocumentReview
from app.pipeline.line_adjudication import check_lettering
from app.pipeline.review_policy import picture_content_confirmed, picture_without_known_fault

LINES = ["晨光茶坊週年慶", "健康花草茶禮盒"]


def test_ocr_reading_every_delivered_line_backs_the_lettering():
    assert check_lettering(LINES, ["晨光茶坊", "週年慶", "健康花草茶禮盒 30 入"]) == (True, [])


def test_a_word_ocr_reads_otherwise_is_reported_with_both_wordings():
    backed, differs = check_lettering(LINES, ["晨光茶坊週年慶", "保健花草茶禮盒"])

    assert not backed
    assert differs == [{"delivered_line": "健康花草茶禮盒", "ocr_reads": "保健花草茶禮盒"}]


@pytest.mark.parametrize("ocr", [[], ["晨光茶坊週年慶"], ["晨光茶坊週年慶", "口口花"]])
def test_a_line_ocr_does_not_find_is_neither_backed_nor_contradicted(ocr):
    assert check_lettering(LINES, ocr) == (False, [])


def test_ocr_confusing_digits_and_latin_letters_contradicts_nothing():
    assert check_lettering(["晨光門市01"], ["晨光門市o1"]) == (False, [])


def test_a_line_the_draft_marked_unreadable_is_not_counted():
    assert check_lettering([*LINES, "[?]限定[?]"], LINES) == (True, [])


def test_no_lettering_at_all_backs_nothing():
    assert check_lettering(["01"], ["01"]) == (False, [])


async def _review(tmp_path, monkeypatch, ocr_lines, *, lettering=LINES, **reading):
    """Review of one picture delivering ``lettering`` whose blind reading is ``reading``."""
    ir, source, model = _picture_page(tmp_path, monkeypatch, ocr_lines)
    ir.blocks[0].payload = {"caption": "活動海報\n" + "\n".join(lettering)}
    from test_document_review import write_delivery
    write_delivery(tmp_path, ir)
    (tmp_path / "outputs/assets_index.jsonl").write_text(json.dumps(
        {"type": "figure_asset", "asset_id": "fig-1", "block_id": "b0", "all_text": lettering,
         "retrieval_text": "活動海報\n" + "\n".join(lettering)}, ensure_ascii=False) + "\n")

    class Reader(type(model)):
        async def query(self, task, payload, image, schema):
            value, tokens = await super().query(task, payload, image, schema)
            if task == "verify_native_reading":
                value["items"][0].update(reading)
            return value, tokens

    _, report = await DocumentReview(config(recovery_enabled=False), Reader(), Reader()).run(
        ir, tmp_path, source_path=source)
    page = report["pages"][0]
    return page, picture_content_confirmed(page, "b0", {"b0"}, "活動海報\n" + "\n".join(lettering))


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "[?]\n[?]花草[?]"])
async def test_a_picture_whose_second_reading_is_empty_is_not_confirmed(tmp_path, monkeypatch, text):
    page, confirmed = await _review(tmp_path, monkeypatch, ["晨光茶坊週年慶"], text=text, complete=False,
                                    observation="海報小字過小，無法辨識。")

    assert not confirmed
    assert "unread_lettering" in {i["failure_kind"] for i in page["image_issues"]}


@pytest.mark.asyncio
async def test_an_empty_second_reading_is_made_up_for_by_ocr_reading_every_line(tmp_path, monkeypatch):
    page, confirmed = await _review(tmp_path, monkeypatch, LINES, text="", complete=False,
                                    observation="海報小字過小，無法辨識。")

    assert confirmed
    assert page["ocr_lettering"]["b0"]["backed"]


@pytest.mark.asyncio
async def test_a_misreading_both_models_share_is_held_when_ocr_reads_otherwise(tmp_path, monkeypatch):
    page, confirmed = await _review(tmp_path, monkeypatch, ["晨光茶坊週年慶", "保健花草茶禮盒"],
                                    text="\n".join(LINES))

    assert not confirmed
    assert [i["failure_kind"] for i in page["image_issues"]] == ["ocr_disagreement"]
    assert "保健花草茶禮盒" in page["image_issues"][0]["detail"]


@pytest.mark.asyncio
async def test_a_picture_all_readers_agree_on_still_passes(tmp_path, monkeypatch):
    page, confirmed = await _review(tmp_path, monkeypatch, LINES, text="\n".join(LINES))

    assert confirmed
    assert page["status"] == "verified"


@pytest.mark.asyncio
async def test_a_picture_delivering_no_lettering_passes_as_before(tmp_path, monkeypatch):
    _, confirmed = await _review(tmp_path, monkeypatch, [], lettering=[], text="", complete=False,
                                 observation="會議照片，背景字跡過小，無法辨識。")

    assert confirmed


def test_held_lettering_is_no_repair_job():
    # Nothing was found wrong, so a re-read (300-600 s) has nothing to fix; only the label changes.
    page = {"images": [{"path": "p.png"}], "review": {"blocks": [
        {"block_id": "b0", "status": "needs_review", "observation": "PaddleOCR reads delivered lettering differently: x"}],
        "issues": []}, "image_issues": [{"block_id": "b0", "failure_kind": "ocr_disagreement",
                                         "detail": "PaddleOCR reads delivered lettering differently: x"}]}

    assert picture_without_known_fault(page, "b0", {"b0"}, "x")
    assert not picture_content_confirmed(page, "b0", {"b0"}, "x")

    from app.pipeline.document_recovery import RecoveryController
    block = SimpleNamespace(block_id="b0", payload={})
    runner = SimpleNamespace(inventory=SimpleNamespace(blocks=lambda page, ir: [block]))
    assert RecoveryController.settled_pictures(runner, None, 0, page, {"b0": "x"}) == {"b0"}


def test_ocr_writing_a_simplified_glyph_contradicts_nothing():
    # PaddleOCR reads 「輕鬆」 as 「輕松」 in an otherwise traditional line.
    assert check_lettering(["輕鬆享受晨光時刻"], ["輕松享受晨光時刻"]) == (True, [])


@pytest.mark.asyncio
async def test_what_an_unfinished_reading_did_read_is_compared(tmp_path, monkeypatch):
    # Mistral 5 Nano often answers complete=false with most lines read (2 of 4 pictures, 2026-12-23), the
    # misread headline among them; none of it was compared.
    page, confirmed = await _review(tmp_path, monkeypatch, [], text="晨光茶坊週年慶\n保健花草茶禮盒", complete=False,
                                    observation="部分小字無法確定。")

    assert not confirmed
    assert "reading_disagreement" in {i["failure_kind"] for i in page["image_issues"]}


@pytest.mark.asyncio
async def test_ocr_settles_an_unfinished_reading_for_the_delivery(tmp_path, monkeypatch):
    page, confirmed = await _review(tmp_path, monkeypatch, LINES, text="晨光茶坊週年慶\n健康花草菜禮盒", complete=False,
                                    observation="部分小字無法確定。")

    assert confirmed
    assert page["line_adjudications"]["b0"][0]["verdict"] == "delivery"


@pytest.mark.asyncio
async def test_an_unfinished_reading_that_agrees_as_far_as_it_goes_passes(tmp_path, monkeypatch):
    # Illegible small print alone is no fault (decided 2026-10-13); a line marked unreadable compares nothing.
    _, confirmed = await _review(tmp_path, monkeypatch, [], text="晨光茶坊週年慶\n[?]花草[?]禮盒", complete=False,
                                 observation="部分小字無法確定。")

    assert confirmed
