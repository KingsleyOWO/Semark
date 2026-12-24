"""Native-Word pages are checked against the Word-rendered PDF text layer, without a model.

On the 47-page Validation report the model audit spent 32 calls / 44 minutes on
pages holding only native Word text and tables, mostly to say 「與來源逐字一致」.
The same conversion's text layer answers that by string comparison, and it is
stricter: it caught an auto-numbered 「1、」, a text box and a name the zh-TW
converter had rewritten, all of which the model audit passed. Whatever it
cannot prove is left to the model audit; it never fails a page on its own.
"""

import fitz
import pytest

from app.models.document_ir import Block, BlockType
from app.pipeline.native_page_check import NativePageText, document_source_text

FONT = "china-t"


def _pdf(tmp_path, pages):
    path = tmp_path / "word.pdf"
    with fitz.open() as pdf:
        for lines in pages:
            page = pdf.new_page()
            for row, line in enumerate(lines):
                page.insert_text((60, 60 + 24 * row), line, fontname=FONT, fontsize=11)
        pdf.save(path)
    return path


def _text(bid, text, order):
    return Block(block_id=bid, type=BlockType.TEXT, page_idx=0, reading_order=order, bbox_norm=[0, 0, 0, 0],
                 payload={"text": text, "word_source": {"source": "native_docx", "block_index": order}})


def _table(bid, cells, order):
    body = "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in cells) + "</table>"
    return Block(block_id=bid, type=BlockType.TABLE, page_idx=0, reading_order=order, bbox_norm=[0, 0, 0, 0],
                 payload={"table_body": body, "word_source": {"source": "native_docx", "block_index": order}})


def _delivered(blocks):
    documents = [{"file": "outputs/documents/main.md", "paragraph": i, "text": b.get_text(),
                  "block_ids": [b.block_id], "binding": "source_marker"} for i, b in enumerate(blocks)]
    chunks = [{"chunk_id": "c0", "content": "\n".join(b.get_text() for b in blocks),
               "block_ids": [b.block_id for b in blocks]}]
    return documents, chunks


def _check(tmp_path, pages, blocks, mapping, target=0, documents=None, chunks=None, **extra):
    """Hand the check what document_review does: the target page's blocks, neighbours apart."""
    evidence = NativePageText(_pdf(tmp_path, pages))
    on_page = [b for b in blocks if target in mapping[b.block_id]]
    nearby = [b for b in blocks if b not in on_page and set(mapping[b.block_id]) & {target - 1, target + 1}]
    delivered = _delivered(blocks)
    return evidence.check(target, on_page, mapping, documents=documents or delivered[0],
                          chunks=delivered[1] if chunks is None else chunks, chunks_required=True,
                          nearby=nearby, **extra)


def test_page_whose_every_printed_line_is_delivered_passes(tmp_path):
    blocks = [_text("b0", "一、計畫摘要", 0), _text("b1", "本計畫協助企業建立品牌識別。", 1)]

    assert _check(tmp_path, [["一、計畫摘要", "本計畫協助企業建立品牌識別。"]], blocks, {"b0": [0], "b1": [0]}) is None


def test_printed_line_missing_from_the_parse_is_left_to_the_model(tmp_path):
    blocks = [_text("b0", "結案報告書", 0)]

    reason = _check(tmp_path, [["結案報告書", "合約編號：示範001"]], blocks, {"b0": [0]})

    assert reason and "合約編號" in reason


def test_delivered_text_that_differs_from_the_source_is_left_to_the_model(tmp_path):
    blocks = [_text("b0", "服務客戶", 0)]

    assert _check(tmp_path, [["服務客户"]], blocks, {"b0": [0]})


def test_block_absent_from_chunks_is_left_to_the_model(tmp_path):
    blocks = [_text("b0", "品牌定位", 0), _text("b1", "品牌承諾", 1)]
    chunks = [{"chunk_id": "c0", "content": "品牌定位", "block_ids": ["b0"]}]

    reason = _check(tmp_path, [["品牌定位", "品牌承諾"]], blocks, {"b0": [0], "b1": [0]}, chunks=chunks)

    assert reason and "b1" in reason


def test_unattributed_delivered_line_is_left_to_the_model(tmp_path):
    blocks = [_text("b0", "品牌定位", 0)]
    documents = _delivered(blocks)[0] + [{"file": "outputs/documents/main.md", "paragraph": 1,
                                          "text": "憑空出現的一行", "block_ids": ["b0"],
                                          "binding": "unbound_neighbor_context"}]

    assert _check(tmp_path, [["品牌定位"]], blocks, {"b0": [0]}, documents=documents)


def test_page_numbers_and_running_headers_are_furniture(tmp_path):
    pages = [["品牌輔導結案報告", f"第{i}章內容段落", str(i + 1)] for i in range(3)]
    blocks = [_text("b0", "第0章內容段落", 0), _text("b1", "第1章內容段落", 1), _text("b2", "第2章內容段落", 2)]

    assert _check(tmp_path, pages, blocks, {"b0": [0], "b1": [1], "b2": [2]}, target=1) is None


def test_source_order_mismatch_is_left_to_the_model(tmp_path):
    blocks = [_text("b0", "第一段", 0), _text("b1", "第二段", 1)]

    assert _check(tmp_path, [["第二段", "第一段"]], blocks, {"b0": [0], "b1": [0]})


def test_table_cell_split_by_a_page_break_still_matches(tmp_path):
    pages = [["項目", "說明", "官網改版"], ["項目", "說明", "與社群內容規劃"]]
    blocks = [_table("t0", [["項目", "說明"], ["網站", "官網改版與社群內容規劃"]], 0)]

    reason = _check(tmp_path, pages, blocks, {"t0": [0, 1]}, target=0)

    # 「網站」 is not printed on either page, so the check must still refuse.
    assert reason and "網站" in reason
    blocks = [_table("t0", [["項目", "說明"], ["官網改版與社群內容規劃"]], 0)]
    assert _check(tmp_path, pages, blocks, {"t0": [0, 1]}, target=0) is None


def test_page_with_a_picture_block_is_not_checked_here(tmp_path):
    picture = Block(block_id="i0", type=BlockType.IMAGE, page_idx=0, reading_order=1, bbox_norm=[0, 0, 0, 0],
                    payload={"img_path": "a.png", "word_source": {"source": "native_docx"}})

    reason = _check(tmp_path, [["品牌定位"]], [_text("b0", "品牌定位", 0), picture], {"b0": [0], "i0": [0]})

    assert reason == "page_has_picture_blocks"


@pytest.mark.parametrize("payload", [{"text": "品牌定位"}, {"text": "品牌定位", "agentic_gap": {"reason": "x"},
                                                           "word_source": {"source": "native_docx"}}])
def test_only_plain_native_word_blocks_qualify(tmp_path, payload):
    block = Block(block_id="b0", type=BlockType.TEXT, page_idx=0, reading_order=0, bbox_norm=[0, 0, 0, 0],
                  payload=payload)

    assert _check(tmp_path, [["品牌定位"]], [block], {"b0": [0]})


def _unbound(text, paragraph=9):
    return {"file": "outputs/documents/main.md", "paragraph": paragraph, "text": text, "block_ids": ["b0"],
            "binding": "unbound_neighbor_context"}


def test_package_labels_around_source_text_are_not_untraceable_output(tmp_path):
    blocks = [_text("b0", "一、經費分攤簡表", 0)]
    documents = _delivered(blocks)[0] + [_unbound("表格名稱：一、經費分攤簡表"), _unbound("表格名稱：Word 表格 4", 10),
                                         _unbound("## 補充原文內容", 11)]

    assert _check(tmp_path, [["一、經費分攤簡表"]], blocks, {"b0": [0]}, documents=documents) is None


def test_package_label_around_text_the_page_never_printed_is_still_refused(tmp_path):
    blocks = [_text("b0", "一、經費分攤簡表", 0)]
    documents = _delivered(blocks)[0] + [_unbound("表格名稱：憑空的名字")]

    assert _check(tmp_path, [["一、經費分攤簡表"]], blocks, {"b0": [0]}, documents=documents)


def test_package_label_around_another_pages_source_text_is_not_untraceable(tmp_path):
    blocks = [_text("b0", "一、經費分攤簡表", 0)]
    documents = _delivered(blocks)[0] + [_unbound("表格名稱：二、總結算表")]
    evidence = NativePageText(_pdf(tmp_path, [["一、經費分攤簡表"]]))
    delivered = _delivered(blocks)

    reason = evidence.check(0, blocks, {"b0": [0]}, documents=documents, chunks=delivered[1],
                            chunks_required=True, document_text="一經費分攤簡表二總結算表")

    assert reason is None


# Replayed on a 61-page report (2026-12-23), the check refused 28 of 49 pages for reasons of its
# own, and each of them went to a model audit of about 140 seconds. The cases below are those reasons.

def test_cell_continued_on_the_next_page_may_hold_a_line_that_is_also_a_running_header(tmp_path):
    pages = [["通路說明", "通路由電話行銷延伸到"], ["實體門市與網路商店並成立", "晴空茶", "專責部門負責經營"],
             ["晴空茶", "第二章"], ["晴空茶", "第三章"]]
    cell = "通路由電話行銷延伸到實體門市與網路商店並成立晴空茶專責部門負責經營"
    blocks = [_text("b0", "通路說明", 0), _table("t1", [[cell]], 1), _text("b2", "第二章", 2), _text("b3", "第三章", 3)]
    mapping = {"b0": [0], "t1": [0, 1], "b2": [2], "b3": [3]}

    assert _check(tmp_path, pages, blocks, mapping, target=0) is None
    assert _check(tmp_path, pages, blocks, mapping, target=1) is None


def test_cell_whose_first_line_ends_the_page_passes_though_the_line_is_short(tmp_path):
    pages = [["銷售通路", "門市"], ["網路商店"]]
    blocks = [_text("b0", "銷售通路", 0), _table("t1", [["門市 網路商店"]], 1)]

    assert _check(tmp_path, pages, blocks, {"b0": [0], "t1": [0, 1]}) is None


def test_short_piece_is_not_put_together_from_the_insides_of_other_lines(tmp_path):
    pages = [["直營門市"], ["網路商店"]]
    blocks = [_text("b0", "直營門市", 0), _table("t1", [["門市網路"]], 1), _text("b2", "網路商店", 2)]

    reason = _check(tmp_path, pages, blocks, {"b0": [0], "t1": [0, 1], "b2": [1]})

    assert reason and "t1: not printed" in reason


def _chart(bid, rows, order, **payload):
    block = _table(bid, rows, order)
    block.payload["word_source"]["chart"] = True
    block.payload.update(payload)
    return block


def test_column_names_written_for_a_word_chart_need_not_be_printed(tmp_path):
    blocks = [_chart("t0", [["項目", "數值"], ["2019", "120"], ["2020", "150"]], 0)]

    assert _check(tmp_path, [["2019", "2020", "120", "150"]], blocks, {"t0": [0]}) is None


def test_column_name_of_an_ordinary_table_must_be_printed(tmp_path):
    blocks = [_table("t0", [["項目", "數值"], ["2019", "120"]], 0)]

    reason = _check(tmp_path, [["2019", "120"]], blocks, {"t0": [0]})

    assert reason and "項目" in reason


def test_title_and_axes_of_a_word_chart_are_part_of_its_block(tmp_path):
    blocks = [_chart("t0", [["項目", "數值"], ["2019", "120"]], 0, table_caption="歷年會員數",
                     table_footnote=["座標軸：年度、人數"])]

    assert _check(tmp_path, [["歷年會員數", "2019", "120", "年度", "人數"]], blocks, {"t0": [0]}) is None


def test_line_printed_inside_a_drawn_chart_belongs_to_the_picture_that_delivers_it(tmp_path):
    blocks = [_text("b0", "會員分析", 0)]
    pages = [["會員分析", "入會年度", "續訂人數"]]

    assert _check(tmp_path, pages, blocks, {"b0": [0]}, picture_text="入會年度\n續訂人數") is None
    reason = _check(tmp_path, pages, blocks, {"b0": [0]}, picture_text="入會年度")
    assert reason and "續訂人數" in reason


def test_paragraph_running_over_the_page_break_keeps_its_place_in_the_order(tmp_path):
    pages = [["執行內容", "本館每週二固定公休其餘時間"], ["照常開放並提供導覽服務"]]
    blocks = [_text("b0", "執行內容", 0), _text("b1", "本館每週二固定公休其餘時間照常開放並提供導覽服務", 1)]

    assert _check(tmp_path, pages, blocks, {"b0": [0], "b1": [0]}) is None


def test_paragraph_running_over_the_page_break_but_printed_before_its_predecessor_is_refused(tmp_path):
    pages = [["本館每週二固定公休其餘時間", "執行內容", "其他說明事項"], ["照常開放並提供導覽服務"]]
    blocks = [_text("b0", "執行內容", 0), _text("b1", "其他說明事項", 1),
              _text("b2", "本館每週二固定公休其餘時間照常開放並提供導覽服務", 2)]

    reason = _check(tmp_path, pages, blocks, {"b0": [0], "b1": [0], "b2": [0]})

    assert reason and "b2: printed out of reading order" in reason


def _text_box(bid, text, order):
    block = _text(bid, text, order)
    block.payload["word_source"]["text_box"] = True
    return block


def test_text_boxes_of_a_drawing_have_no_place_in_the_printed_order(tmp_path):
    blocks = [_text("b0", "品牌定位圖", 0), _text_box("b1", "價格高", 1), _text_box("b2", "價格低", 2)]

    assert _check(tmp_path, [["品牌定位圖", "價格低", "價格高"]], blocks, {"b0": [0], "b1": [0], "b2": [0]}) is None


def test_text_box_that_is_not_printed_is_still_refused(tmp_path):
    blocks = [_text("b0", "品牌定位圖", 0), _text_box("b1", "價格高", 1)]

    reason = _check(tmp_path, [["品牌定位圖"]], blocks, {"b0": [0], "b1": [0]})

    assert reason and "b1: not printed" in reason


def test_untraceable_line_without_a_letter_or_digit_delivers_nothing(tmp_path):
    blocks = [_text("b0", "品牌定位", 0)]
    documents = _delivered(blocks)[0] + [_unbound("[?]\n\n[?]\n")]

    assert _check(tmp_path, [["品牌定位"]], blocks, {"b0": [0]}, documents=documents) is None


def test_line_several_blocks_could_own_does_not_set_the_delivered_order(tmp_path):
    blocks = [_text("b0", "執行進度", 0), _table("t1", [["期間", "內容"]], 1)]
    label = {"file": "outputs/documents/main.md", "paragraph": 0, "text": "內容類型：來源表格",
             "block_ids": ["t1"], "binding": "ambiguous_source_occurrence"}
    documents = [label] + [{**d, "paragraph": d["paragraph"] + 1} for d in _delivered(blocks)[0]]

    assert _check(tmp_path, [["執行進度", "期間", "內容"]], blocks, {"b0": [0], "t1": [0]}, documents=documents) is None


def test_blocks_delivered_in_another_order_are_still_refused(tmp_path):
    blocks = [_text("b0", "執行進度", 0), _text("b1", "執行期間", 1)]
    documents = list(reversed(_delivered(blocks)[0]))

    assert _check(tmp_path, [["執行進度", "執行期間"]], blocks, {"b0": [0], "b1": [0]}, documents=documents)


def _titled(blocks, title):
    """The delivery as packaged: the document's title heads its file, the other blocks follow in their order."""
    rest = [b for b in blocks if b is not title]
    return [{"file": "outputs/documents/main.md", "paragraph": 0, "text": f"# {title.get_text()}\n",
             "block_ids": [title.block_id], "binding": "source_text"},
            *({"file": "outputs/documents/main.md", "paragraph": i, "text": b.get_text(),
               "block_ids": [b.block_id], "binding": "source_text"} for i, b in enumerate(rest, 1))]


def test_the_title_a_delivery_opens_its_file_with_is_not_out_of_order(tmp_path):
    # A cover printing a contract number above the title went to a model audit for its order alone (2026-12-24).
    blocks = [_text("b0", "合約編號：示範001", 0), _text("b1", "結案報告書", 1), _text("b2", "執行單位：晴空茶坊", 2)]

    assert _check(tmp_path, [["合約編號：示範001", "結案報告書", "執行單位：晴空茶坊"]], blocks,
                  {"b0": [0], "b1": [0], "b2": [0]}, documents=_titled(blocks, blocks[1])) is None


def test_blocks_after_the_title_delivered_in_another_order_are_still_refused(tmp_path):
    blocks = [_text("b0", "合約編號：示範001", 0), _text("b1", "結案報告書", 1), _text("b2", "執行單位：晴空茶坊", 2),
              _text("b3", "執行期間：一月至六月", 3)]
    documents = _titled([blocks[0], blocks[1], blocks[3], blocks[2]], blocks[1])

    assert _check(tmp_path, [["合約編號：示範001", "結案報告書", "執行單位：晴空茶坊", "執行期間：一月至六月"]], blocks,
                  {b.block_id: [0] for b in blocks}, documents=documents) == "delivered out of reading order"


def test_a_heading_delivered_ahead_of_its_place_further_down_the_file_is_still_refused(tmp_path):
    blocks = [_text("b0", "一、計畫概述", 0), _text("b1", "本計畫輔導三家門市。", 1), _text("b2", "二、執行成果", 2)]
    documents = [{"file": "outputs/documents/main.md", "paragraph": i, "text": text, "block_ids": [bid],
                  "binding": "source_text"}
                 for i, (bid, text) in enumerate([("b0", "# 一、計畫概述\n"), ("b2", "# 二、執行成果\n"),
                                                  ("b1", "本計畫輔導三家門市。")])]

    assert _check(tmp_path, [["一、計畫概述", "本計畫輔導三家門市。", "二、執行成果"]], blocks,
                  {"b0": [0], "b1": [0], "b2": [0]}, documents=documents) == "delivered out of reading order"


def _parts(block_id, *contents):
    return [{"chunk_id": f"c0_part{i}", "content": content, "block_ids": [block_id]} for i, content in enumerate(contents)]


def test_cell_delivered_over_three_chunks_is_delivered(tmp_path):
    cell = "第一年建立品牌識別第二年拓展實體通路第三年經營會員社群"
    blocks = [_table("t0", [[cell]], 0)]
    chunks = _parts("t0", "第一年建立品牌識別第二年", "品牌識別第二年拓展實體通路第三年", "通路第三年經營會員社群")

    assert _check(tmp_path, [[cell]], blocks, {"t0": [0]}, chunks=chunks) is None


def test_cell_whose_middle_no_chunk_delivers_is_refused(tmp_path):
    cell = "第一年建立品牌識別第二年拓展實體通路第三年經營會員社群"
    blocks = [_table("t0", [[cell]], 0)]
    chunks = _parts("t0", "第一年建立品牌識別第二年", "第三年經營會員社群")

    reason = _check(tmp_path, [[cell]], blocks, {"t0": [0]}, chunks=chunks)

    assert reason and "t0: not delivered in its chunks" in reason


def test_title_of_a_word_chart_is_source_text_a_package_label_may_carry():
    chart = _chart("t0", [["項目", "數值"], ["2019", "120"]], 0, table_caption="歷年會員數")

    assert "歷年會員數" in document_source_text([chart])


# A page of nothing but pictures (2026-12-23: 11 of 61 pages, two screenshots each) went to the
# model audit as "page_has_no_blocks": the check was only ever given the page's text.

def _with_pictures(tmp_path, lines, count=1):
    """A one-page PDF printing ``lines`` and drawing ``count`` pictures."""
    from PIL import Image

    path = _pdf(tmp_path, [lines])
    with fitz.open(path) as pdf:
        for index in range(count):
            picture = tmp_path / f"shot{index}.png"
            Image.new("RGB", (120 + index, 80), (200, 30 * index, 0)).save(picture)
            pdf[0].insert_image(fitz.Rect(60, 200 + 100 * index, 180, 280 + 100 * index), filename=str(picture))
        pdf.saveIncr()
    return NativePageText(path)


def _only_pictures(evidence, **extra):
    return evidence.check(0, [], {}, documents=[], chunks=[], chunks_required=True, **extra)


def test_a_page_of_nothing_but_its_parsed_pictures_passes(tmp_path):
    assert _only_pictures(_with_pictures(tmp_path, [], count=2), expected_pictures=2) is None


def test_a_page_of_pictures_printing_a_line_nobody_parsed_is_left_to_the_model(tmp_path):
    reason = _only_pictures(_with_pictures(tmp_path, ["活動期間：三月一日至三月七日"]), expected_pictures=1)

    assert reason and "活動期間" in reason


def test_a_page_of_pictures_printing_only_their_own_lettering_passes(tmp_path):
    evidence = _with_pictures(tmp_path, ["歷年會員數"])

    assert _only_pictures(evidence, expected_pictures=1, picture_text="歷年會員數\n單位：人") is None


def test_a_page_of_pictures_drawing_one_more_than_was_parsed_is_left_to_the_model(tmp_path):
    reason = _only_pictures(_with_pictures(tmp_path, [], count=2), expected_pictures=1)

    assert reason == "2 drawn picture(s) on the page, 1 parsed"


def test_a_page_with_no_block_and_no_picture_is_left_to_the_model(tmp_path):
    assert _only_pictures(NativePageText(_pdf(tmp_path, [["孤立的一行"]]))) == "page_has_no_blocks"


# Run of 2026-12-24 (61 pages): one finding failed a whole page, and the page then went to a model
# audit. Seven pages did, five failed there, and 18 paragraphs and tables the print proves word for
# word were held back with them. Below, each block is proven by itself and the page's own
# findings (a line or a picture nobody parsed) are kept apart from its blocks.

def _examine(tmp_path, pages, blocks, mapping, target=0, chunks=None, **extra):
    evidence = NativePageText(_pdf(tmp_path, pages))
    on_page = [b for b in blocks if target in mapping[b.block_id]]
    nearby = [b for b in blocks if b not in on_page and set(mapping[b.block_id]) & {target - 1, target + 1}]
    delivered = _delivered(blocks)
    return evidence.examine(target, on_page, mapping, documents=delivered[0],
                            chunks=delivered[1] if chunks is None else chunks, chunks_required=True,
                            nearby=nearby, **extra)


def test_a_page_with_nothing_to_object_to_is_proven(tmp_path):
    blocks = [_text("b0", "一、計畫摘要", 0), _text("b1", "本計畫協助企業建立品牌識別。", 1)]

    proof = _examine(tmp_path, [["一、計畫摘要", "本計畫協助企業建立品牌識別。"]], blocks, {"b0": [0], "b1": [0]})

    assert proof.proven and not proof.faults and not proof.loose and not proof.order


def test_a_block_the_page_does_not_print_fails_alone(tmp_path):
    blocks = [_text("b0", "結案報告書", 0), _text("b1", "合約編號：示範001", 1), _text("b2", "執行單位：晴空茶坊", 2)]

    proof = _examine(tmp_path, [["結案報告書", "合約編號：示", "執行單位：晴空茶坊"]], blocks,
                     {"b0": [0], "b1": [0], "b2": [0]})

    assert list(proof.faults) == ["b1"]
    assert proof.faults["b1"].startswith("not printed on its source page(s): 合約編號示範001")
    # The part of it the page does print is its own, not a line nobody parsed.
    assert proof.loose == [] and not proof.proven


def test_every_block_that_fails_is_named_with_its_own_reason(tmp_path):
    blocks = [_text("b0", "品牌定位", 0), _text("b1", "品牌承諾", 1), _text("b2", "品牌個性", 2)]
    chunks = [{"chunk_id": "c0", "content": "品牌定位品牌個性", "block_ids": ["b0", "b2"]}]

    proof = _examine(tmp_path, [["品牌定位", "品牌承諾"]], blocks, {"b0": [0], "b1": [0], "b2": [0]}, chunks=chunks)

    assert proof.faults == {"b1": "not delivered in its chunks: 品牌承諾",
                            "b2": "not printed on its source page(s): 品牌個性"}


def test_a_printed_line_nobody_parsed_is_the_pages_finding_and_fails_no_block(tmp_path):
    blocks = [_text("b0", "結案報告書", 0)]

    proof = _examine(tmp_path, [["結案報告書", "活動期間：三月一日", "活動地點：晴空茶坊"]], blocks, {"b0": [0]})

    assert proof.faults == {}
    assert proof.loose == ["printed line not in the parse: 活動期間三月一日", "printed line not in the parse: 活動地點晴空茶坊"]


def test_a_drawn_picture_nobody_parsed_is_the_pages_finding_and_fails_no_block(tmp_path):
    evidence = _with_pictures(tmp_path, ["品牌定位"], count=2)
    blocks = [_text("b0", "品牌定位", 0)]
    documents, chunks = _delivered(blocks)

    proof = evidence.examine(0, blocks, {"b0": [0]}, documents=documents, chunks=chunks, chunks_required=True,
                             expected_pictures=1)

    assert proof.faults == {} and proof.loose == ["2 drawn picture(s) on the page, 1 parsed"]


def test_a_page_holding_a_picture_drawn_in_parts_is_not_held_to_a_count_of_them(tmp_path):
    # A picture Word keeps as a vector drawing is painted as dozens of fragments: 33 on one page for one picture.
    evidence = _with_pictures(tmp_path, ["品牌定位"], count=2)
    blocks = [_text("b0", "品牌定位", 0)]
    documents, chunks = _delivered(blocks)

    proof = evidence.examine(0, blocks, {"b0": [0]}, documents=documents, chunks=chunks, chunks_required=True,
                             expected_pictures=None)

    assert proof.proven


def test_a_block_that_is_no_plain_word_text_fails_alone(tmp_path):
    blocks = [_text("b0", "品牌定位", 0), _text("b1", "品牌承諾", 1)]
    blocks[1].payload["agentic_gap"] = {"reason": "x"}

    proof = _examine(tmp_path, [["品牌定位", "品牌承諾"]], blocks, {"b0": [0], "b1": [0]})

    assert proof.faults == {"b1": "not a plain native Word block"}


def test_a_page_printing_only_the_end_of_the_cell_before_it_is_proven_with_no_block_of_its_own(tmp_path):
    # One page of the report held nothing but 「（綁定率5%）」-like words: the last line of the row above.
    pages = [["方案說明", "年繳方案享有專屬折扣"], ["（續約率八成）"], ["下一章"]]
    blocks = [_text("b0", "方案說明", 0), _table("t1", [["年繳方案享有專屬折扣（續約率八成）"]], 1), _text("b2", "下一章", 2)]

    proof = _examine(tmp_path, pages, blocks, {"b0": [0], "t1": [0], "b2": [2]}, target=1)

    assert proof.proven


def test_a_page_with_no_block_printing_a_line_nobody_parsed_is_not_proven(tmp_path):
    pages = [["方案說明"], ["孤立的一行"], ["下一章"]]
    blocks = [_text("b0", "方案說明", 0), _text("b2", "下一章", 1)]

    proof = _examine(tmp_path, pages, blocks, {"b0": [0], "b2": [2]}, target=1)

    assert proof.loose == ["printed line not in the parse: 孤立的一行"]


def test_an_empty_page_is_proven(tmp_path):
    pages = [["方案說明"], [], ["下一章"]]
    blocks = [_text("b0", "方案說明", 0), _text("b2", "下一章", 1)]

    assert _examine(tmp_path, pages, blocks, {"b0": [0], "b2": [2]}, target=1).proven


def test_a_page_with_no_block_and_no_words_that_draws_a_figure_is_not_proven(tmp_path):
    path = _pdf(tmp_path, [["方案說明"], [], ["下一章"]])
    with fitz.open(path) as pdf:
        pdf[1].draw_rect(fitz.Rect(80, 120, 380, 420), color=(0, 0, 1), fill=(0.8, 0.9, 1))
        pdf[1].draw_circle(fitz.Point(230, 270), 90, color=(1, 0, 0))
        pdf.saveIncr()

    proof = NativePageText(path).examine(1, [], {}, documents=[], chunks=[], chunks_required=True)

    assert proof.loose == ["the page draws shapes and holds no parsed block"]


def test_rules_and_cell_borders_on_a_page_with_no_block_are_no_figure(tmp_path):
    path = _pdf(tmp_path, [["方案說明"], [], ["下一章"]])
    with fitz.open(path) as pdf:
        pdf[1].draw_line(fitz.Point(60, 80), fitz.Point(500, 80))
        pdf[1].draw_rect(fitz.Rect(60, 100, 500, 101), fill=(0, 0, 0))
        pdf.saveIncr()

    assert NativePageText(path).examine(1, [], {}, documents=[], chunks=[], chunks_required=True).proven


def test_blocks_printed_in_another_order_leave_the_order_open_and_fail_no_block(tmp_path):
    blocks = [_text("b0", "第一段", 0), _text("b1", "第二段", 1)]

    proof = _examine(tmp_path, [["第二段", "第一段"]], blocks, {"b0": [0], "b1": [0]})

    assert proof.faults == {} and proof.loose == []
    assert proof.order == ["b1: printed out of reading order"]


def test_the_first_finding_of_a_page_is_what_the_whole_page_check_answers(tmp_path):
    blocks = [_text("b0", "品牌定位", 0), _text("b1", "品牌承諾", 1)]

    assert _check(tmp_path, [["品牌定位", "活動期間"]], blocks, {"b0": [0], "b1": [0]}) == (
        "b1: not printed on its source page(s): 品牌承諾")


# Word keeps some pictures as drawings (a metafile, an SVG beside a PNG). The page then paints strokes
# or fragments no pixel comparison matches, and prints the picture's words in its text layer: on one
# page 84 of a chart's 92 delivered lines stood there as lines of their own (2026-12-24).

CHART = ["入會年度", "新會員人數", "續訂會員數", "2031", "1,250", "41.75%"]


def test_the_page_printing_a_pictures_lettering_is_found_among_the_pages_it_may_be_on(tmp_path):
    evidence = NativePageText(_pdf(tmp_path, [["會員分析", "下圖為歷年統計"], [*CHART, "5"], ["結論"]]))

    assert evidence.page_printing([*CHART, "資料來源：本公司整理"], [0, 1, 2]) == 1
    assert evidence.prints(1, CHART) and not evidence.prints(0, CHART)


def test_lettering_two_pages_print_alike_is_on_neither_for_sure(tmp_path):
    evidence = NativePageText(_pdf(tmp_path, [CHART, CHART]))

    assert evidence.page_printing(CHART, [0, 1]) is None


def test_a_line_or_two_printed_alike_does_not_place_a_picture(tmp_path):
    evidence = NativePageText(_pdf(tmp_path, [["入會年度", "新會員人數", "其他內容"], ["結論"]]))

    assert evidence.page_printing(CHART, [0, 1]) is None


def test_numbers_and_short_labels_are_met_by_accident_and_place_no_picture(tmp_path):
    evidence = NativePageText(_pdf(tmp_path, [["2031", "715", "62%", "480", "一月", "二月", "三月"], ["結論"]]))

    assert evidence.page_printing(["2031", "715", "62%", "480", "一月", "二月", "三月"], [0, 1]) is None


def test_a_page_printing_a_small_part_of_long_lettering_is_not_its_page(tmp_path):
    evidence = NativePageText(_pdf(tmp_path, [CHART[:3], ["結論"]]))
    slide = [*CHART[:3], *(f"第{i}項服務內容說明" for i in range(12))]

    assert evidence.page_printing(slide, [0, 1]) is None


def test_values_of_a_word_chart_the_page_does_not_print_fail_it_with_their_origin(tmp_path):
    blocks = [_text("b0", "營收概況", 0),
              _chart("t1", [["項目", "數值"], ["2019", "120"]], 1, table_caption="歷年營收", table_footnote=["座標軸：年度、金額"])]

    proof = _examine(tmp_path, [["營收概況", "歷年營收", "年度", "金額"]], blocks, {"b0": [0], "t1": [0]})

    assert proof.loose == [] and list(proof.faults) == ["t1"]
    assert proof.faults["t1"] == "values of a Word chart, taken from the data the file stores; the page does not print: 2019"


# A picture Word keeps as a drawing is drawn on its page inside a frame of the size the file gives
# it, and the frame is clipped: what the page prints inside is the picture's own lettering.
SLIDE = ["方案比較", "基本方案每月三百元", "進階方案每月五百元", "尊榮方案每月九百元"]
STORES = ["門市據點", "台北信義門市", "台中公益門市", "高雄夢時代門市"]


def _framed(tmp_path, *frames, after=("以上為方案說明",), after_at=780, twice=0):
    """A page of body lines around framed drawings: each frame is (x, y, width, height, lines).

    ``twice`` clips each frame a second time, that much wider at its left and top.
    """
    path = tmp_path / "word.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 40), "營運概況", fontname=FONT, fontsize=11)
        for x, y, width, height, lines in frames:
            drawn = set(page.get_contents())
            for row, line in enumerate(lines):
                page.insert_text((x + 20, y + 30 + 20 * row), line, fontname=FONT, fontsize=8)
            bottom = page.rect.height - y - height
            clip = f"q {x} {bottom} {width} {height} re W n\n".encode()
            if twice:
                clip = f"q {x - twice} {bottom} {width + twice} {height + twice} re W n\n".encode() + clip
            for xref in set(page.get_contents()) - drawn:
                pdf.update_stream(xref, clip + pdf.xref_stream(xref) + (b"\nQ" * (2 if twice else 1)) + b"\n")
        for row, line in enumerate(after):
            page.insert_text((60, after_at + 20 * row), line, fontname=FONT, fontsize=11)
        pdf.save(path)
    return NativePageText(path)


def _corners(frame):
    return [round(value) for value in frame]


def test_the_frame_of_a_drawn_picture_is_the_region_of_its_size_that_prints_its_lettering(tmp_path):
    evidence = _framed(tmp_path, (60, 100, 400, 225, [*SLIDE, "版權所有 北辰測試所", "12.5%"]))

    frame = evidence.picture_frame(0, [400, 225], SLIDE)

    assert _corners(frame) == [60, 100, 460, 325]
    assert evidence.printed_within(0, frame) == [*SLIDE, "版權所有 北辰測試所", "12.5%"]


def test_a_frame_a_point_off_the_size_the_file_gives_is_still_the_pictures(tmp_path):
    evidence = _framed(tmp_path, (60, 100, 399, 224, SLIDE))

    assert _corners(evidence.picture_frame(0, [400.2, 225.1], SLIDE)) == [60, 100, 459, 324]


def test_a_region_of_another_size_is_not_the_pictures_frame(tmp_path):
    evidence = _framed(tmp_path, (60, 100, 400, 225, SLIDE))

    assert evidence.picture_frame(0, [400, 230], SLIDE) is None
    assert evidence.picture_frame(0, [395, 225], SLIDE) is None


def test_a_region_of_the_pictures_size_printing_other_words_is_not_its_frame(tmp_path):
    evidence = _framed(tmp_path, (60, 100, 400, 225, STORES))

    assert evidence.picture_frame(0, [400, 225], SLIDE) is None


def test_of_two_frames_of_one_size_a_picture_has_the_one_printing_its_lettering(tmp_path):
    evidence = _framed(tmp_path, (60, 100, 400, 225, SLIDE), (60, 400, 400, 225, STORES))

    assert _corners(evidence.picture_frame(0, [400, 225], SLIDE)) == [60, 100, 460, 325]
    assert _corners(evidence.picture_frame(0, [400, 225], STORES)) == [60, 400, 460, 625]


def test_two_frames_printing_a_pictures_lettering_alike_are_neither_its_frame_for_sure(tmp_path):
    evidence = _framed(tmp_path, (60, 100, 400, 225, SLIDE), (60, 400, 400, 225, SLIDE))

    assert evidence.picture_frame(0, [400, 225], SLIDE) is None


def test_a_frame_the_page_clips_twice_a_hair_apart_is_one_frame(tmp_path):
    # One slide of a 61-page report was clipped to two regions half a point apart (2026-12-24).
    evidence = _framed(tmp_path, (60, 100, 400, 225, SLIDE), twice=0.5)

    assert _corners(evidence.picture_frame(0, [400, 225], SLIDE)) == [60, 100, 460, 325]


def test_a_page_that_prints_a_pictures_words_with_no_frame_around_them_has_no_frame_for_it(tmp_path):
    evidence = NativePageText(_pdf(tmp_path, [["營運概況", *SLIDE]]))

    assert evidence.picture_frame(0, [400, 225], SLIDE) is None


def test_a_line_the_edge_of_a_frame_only_brushes_is_not_printed_within_it(tmp_path):
    # The line under the frame stands a hair into it, as a paragraph set tight under a picture does.
    evidence = _framed(tmp_path, (60, 100, 400, 225, SLIDE), after_at=333)

    assert evidence.printed_within(0, evidence.picture_frame(0, [400, 225], SLIDE)) == SLIDE
