"""What a page prints inside a picture it draws as text is that picture's lettering, and is delivered with it.

Run of 2026-12-24 (61 pages): Word kept three slides as drawings, so their pages print the slides'
words as text. One line of small print on one slide was in no reader's draft: its page was held for
"a printed line not in the parse" and the line reached no delivery. The page clips each such picture
to a frame of the size the file displays it at, so the lines printed inside that frame are known to
be the picture's, and the ones its draft lacks are written into it.
"""
import json

import fitz
import pytest

from app.pipeline.document_review import DocumentReview
from tests.test_picture_cross_reading import POSTER, TEXTS, Run, config

SLIDE = ["方案比較", "基本方案每月三百元", "進階方案每月五百元", "尊榮方案每月九百元"]
STORES = ["門市據點", "台北信義門市", "台中公益門市", "高雄夢時代門市"]
CREDIT = "版權所有 北辰測試所"
UNPARSED = "printed line not in the parse: "


def _slide(run, bid, drafted, printed, frame=(60, 400, 400, 180), extent=None, painted=False):
    """One more picture, kept as a drawing: its page prints ``printed`` inside a frame of the size the file gives it."""
    run.add_picture(bid, name=f"{bid}.png" if painted else None, drafted=drafted)
    x, y, width, height = frame
    run.ir.get_block(bid).payload["word_source"]["extent"] = list(extent or (width, height))
    with fitz.open(run.root / "rendered.pdf") as pdf:
        page = pdf[0]
        drawn = set(page.get_contents())
        for row, line in enumerate(printed):
            page.insert_text((x + 20, y + 30 + 20 * row), line, fontname="china-t", fontsize=8)
        clip = f"q {x} {page.rect.height - y - height} {width} {height} re W n\n".encode()
        for xref in set(page.get_contents()) - drawn:
            pdf.update_stream(xref, clip + pdf.xref_stream(xref) + b"\nQ\n")
        pdf.saveIncr()


def _report(tmp_path, monkeypatch, body=TEXTS):
    return Run(tmp_path, monkeypatch, POSTER, "\n".join(POSTER), POSTER, printed=list(body))


def _lettering(run, bid):
    drafts = map(json.loads, (run.root / "outputs/enrichments.jsonl").read_text().splitlines())
    return next(draft["output"]["all_text"] for draft in drafts if draft["block_id"] == bid)


@pytest.mark.asyncio
async def test_a_line_the_page_prints_inside_a_drawn_picture_is_delivered_with_that_picture(tmp_path, monkeypatch):
    run = _report(tmp_path, monkeypatch)
    _slide(run, "slide", SLIDE, [*SLIDE, CREDIT])

    await run.review()

    assert _lettering(run, "slide") == [*SLIDE, CREDIT] and CREDIT in run.delivered()
    assert (run.page["status"], run.page["reason"]) == ("verified", "native_text_and_picture_lettering_match")
    assert run.page["picture_lettering"]["slide"]["evidence"] == "lettering_printed"
    assert run.report["picture_corrections"]["lines_printed"] == 1 and run.rebuilt == 1
    assert run.model.asked("audit_page") == []


@pytest.mark.asyncio
async def test_a_number_the_page_prints_inside_a_drawn_picture_is_no_page_number(tmp_path, monkeypatch):
    # A line of digits alone is taken for a page number anywhere else on a page and is never asked after.
    run = _report(tmp_path, monkeypatch)
    _slide(run, "slide", SLIDE, [*SLIDE, "86%"])

    await run.review()

    assert _lettering(run, "slide") == [*SLIDE, "86%"]


@pytest.mark.asyncio
async def test_a_line_printed_outside_the_frame_of_the_picture_stays_the_pages_finding(tmp_path, monkeypatch):
    run = _report(tmp_path, monkeypatch, [*TEXTS, "附註：資料截至去年底"])
    _slide(run, "slide", SLIDE, SLIDE)

    await run.review()

    assert _lettering(run, "slide") == SLIDE and run.rebuilt == 0
    assert (run.page["status"], run.page["reason"]) == ("needs_review", "native_text_unproven")
    assert run.page["review"]["issues"] == [UNPARSED + "附註資料截至去年底"]


@pytest.mark.asyncio
async def test_each_of_two_drawn_pictures_of_one_size_gets_the_lines_of_its_own_frame(tmp_path, monkeypatch):
    run = _report(tmp_path, monkeypatch)
    _slide(run, "slide", SLIDE, [*SLIDE, CREDIT], frame=(60, 400, 400, 180))
    _slide(run, "stores", STORES, [*STORES, "營業至晚間十點"], frame=(60, 600, 400, 180))

    await run.review()

    assert _lettering(run, "slide") == [*SLIDE, CREDIT]
    assert _lettering(run, "stores") == [*STORES, "營業至晚間十點"]
    assert run.page["status"] == "verified"


@pytest.mark.asyncio
async def test_a_picture_the_page_frames_at_no_such_size_is_given_no_line(tmp_path, monkeypatch):
    run = _report(tmp_path, monkeypatch)
    _slide(run, "slide", SLIDE, [*SLIDE, CREDIT], extent=(300, 180))

    await run.review()

    assert _lettering(run, "slide") == SLIDE
    assert run.page["review"]["issues"] == [UNPARSED + "版權所有北辰測試所"]


@pytest.mark.asyncio
async def test_a_picture_parsed_without_its_size_is_given_no_line(tmp_path, monkeypatch):
    # A run parsed before the size was recorded, or a picture that is one shape of a group.
    run = _report(tmp_path, monkeypatch)
    _slide(run, "slide", SLIDE, [*SLIDE, CREDIT])
    del run.ir.get_block("slide").payload["word_source"]["extent"]

    await run.review()

    assert _lettering(run, "slide") == SLIDE


@pytest.mark.asyncio
async def test_words_printed_over_a_picture_the_page_paints_are_not_its_lettering(tmp_path, monkeypatch):
    # A painted picture's lettering is in its pixels: text printed over it is other content.
    run = _report(tmp_path, monkeypatch)
    _slide(run, "photo", SLIDE, [*SLIDE, CREDIT], painted=True)

    await run.review()

    assert CREDIT not in _lettering(run, "photo")
    assert run.page["review"]["issues"][-1] == UNPARSED + "版權所有北辰測試所"


@pytest.mark.asyncio
async def test_a_review_run_again_adds_the_printed_line_once_and_builds_nothing_again(tmp_path, monkeypatch):
    run = _report(tmp_path, monkeypatch)
    _slide(run, "slide", SLIDE, [*SLIDE, CREDIT])
    await run.review()
    drafts, report = (tmp_path / "outputs/enrichments.jsonl").read_bytes(), run.report["picture_corrections"]

    await run.review()

    assert (tmp_path / "outputs/enrichments.jsonl").read_bytes() == drafts and run.rebuilt == 1
    assert run.report["picture_corrections"] == report and run.page["status"] == "verified"


@pytest.mark.asyncio
async def test_without_a_way_to_render_the_delivery_again_no_printed_line_is_written(tmp_path, monkeypatch):
    run = _report(tmp_path, monkeypatch)
    _slide(run, "slide", SLIDE, [*SLIDE, CREDIT])
    drafts = (tmp_path / "outputs/enrichments.jsonl").read_bytes()

    _, report = await DocumentReview(config(), run.model, run.model).run(run.ir, tmp_path, source_path=run.word)

    assert (tmp_path / "outputs/enrichments.jsonl").read_bytes() == drafts
    assert report["pages"][0]["review"]["issues"] == [UNPARSED + "版權所有北辰測試所"]
