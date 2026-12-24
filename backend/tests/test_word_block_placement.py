"""A block no page text or pixel match places still gets a page where the file's own order leaves one.

On a 61-page report (2026-12-24) ten blocks had no page: a text box the page render clips, a
chart whose values are not printed, a logo too plain to match by pixels, an empty layout table and
four pictures drawn as vectors. A block without a page is checked by nobody, and a model shown its
page calls it missing: 7 pages went to a model audit for it and 5 failed. Each case below is one
of those blocks.
"""

from app.models.document_ir import Block, BlockType
from app.pipeline.review_sources import SourceInventory
from app.pipeline.word_mapping import locate_word_blocks


def text(bid, words, order):
    return Block(block_id=bid, type=BlockType.TEXT, page_idx=0, reading_order=order, payload={"text": words})


def chart(bid, title, order):
    return Block(block_id=bid, type=BlockType.TABLE, page_idx=0, reading_order=order, payload={
        "table_body": "<table><tr><td>項目</td><td>數值</td></tr><tr><td>2019</td><td>120</td></tr></table>",
        "table_caption": title, "table_footnote": ["座標軸：年度、人數"],
        "word_source": {"source": "native_docx", "chart": True}})


def picture(bid, order, **source):
    return Block(block_id=bid, type=BlockType.IMAGE, page_idx=0, reading_order=order,
                 payload={"img_path": bid + ".png", "word_source": {"source": "native_docx", **source}})


def test_a_word_chart_is_on_the_page_that_prints_its_title():
    blocks = [text("a", "會員概況說明", 0), chart("c", "歷年會員數", 1), text("b", "通路概況說明", 2)]

    mapping, details = locate_word_blocks(blocks, ["會員概況說明歷年會員數", "通路概況說明"])

    assert mapping["c"] == [0]
    assert details["c"]["method"] == "chart_title"


def test_a_chart_title_printed_on_two_pages_is_settled_by_the_blocks_around_it():
    blocks = [text("a", "會員概況說明", 0), chart("c", "歷年會員數", 1), text("b", "通路概況說明", 2)]
    pages = ["目錄歷年會員數", "會員概況說明歷年會員數通路概況說明"]

    mapping, _ = locate_word_blocks(blocks, pages)

    assert mapping["c"] == [1]


def test_a_chart_whose_title_no_page_prints_is_not_given_a_page_by_its_name():
    blocks = [text("a", "會員概況說明", 0), chart("c", "Word 圖表 1", 1), text("b", "通路概況說明", 2)]

    mapping, _ = locate_word_blocks(blocks, ["會員概況說明", "通路概況說明"])

    assert mapping["c"] == []


def test_a_block_no_page_prints_is_on_the_page_both_its_neighbours_are_on():
    # Word holds 「合約編號：示範001」 in a text box; the page render clips it to 「合約編號：示」.
    blocks = [text("a", "結案報告書", 0), text("box", "合約編號：示範001", 1), text("b", "執行單位：晴空茶坊", 2)]

    mapping, details = locate_word_blocks(blocks, ["結案報告書合約編號示執行單位晴空茶坊", "第二頁內容"])

    assert mapping["box"] == [0]
    assert details["box"]["method"] == "between_neighbours"
    assert details["box"]["anchor_block_ids"] == ["a", "b"]


def test_a_block_before_the_first_located_one_is_on_the_first_page_with_it():
    blocks = [text("box", "合約編號：示範001", 0), text("a", "結案報告書", 1)]

    mapping, _ = locate_word_blocks(blocks, ["結案報告書", "第二頁內容"])

    assert mapping["box"] == [0]


def test_a_block_after_the_last_located_one_is_on_the_last_page_with_it():
    blocks = [text("a", "附錄說明", 0), text("box", "合約編號：示範001", 1)]

    mapping, _ = locate_word_blocks(blocks, ["第一頁內容", "附錄說明"])

    assert mapping["box"] == [1]


def test_a_block_between_neighbours_on_two_pages_stays_without_a_page():
    blocks = [text("a", "第一頁段落", 0), text("box", "合約編號：示範001", 1), text("b", "第二頁段落", 2)]

    mapping, details = locate_word_blocks(blocks, ["第一頁段落", "第二頁段落"])

    assert mapping["box"] == []
    assert details["box"]["method"] == "unresolved"
    assert details["box"]["page_interval"] == [0, 1]


def test_a_block_whose_text_is_printed_elsewhere_is_not_moved_between_its_neighbours():
    blocks = [text("a", "第二頁開頭", 0), text("h", "重複的標題", 1), text("b", "第二頁結尾", 2)]

    mapping, _ = locate_word_blocks(blocks, ["重複的標題", "第二頁開頭第二頁結尾", "重複的標題"])

    assert mapping["h"] == []


def test_a_picture_no_page_render_matched_is_on_the_page_both_its_neighbours_are_on():
    blocks = [text("a", "會員概況說明", 0), picture("drawn", 1), text("b", "通路概況說明", 2)]

    mapping, details = locate_word_blocks(blocks, ["封面", "會員概況說明通路概況說明"])

    assert mapping["drawn"] == [1]
    assert details["drawn"]["method"] == "between_neighbours"


def test_neighbours_placed_by_their_neighbours_place_nothing_further():
    # Only blocks a page's own text or pixels placed bound the others.
    blocks = [text("a", "會員概況說明", 0), text("box", "合約編號：示範001", 1), picture("drawn", 2),
              text("b", "通路概況說明", 3)]

    mapping, details = locate_word_blocks(blocks, ["會員概況說明", "通路概況說明"])

    assert mapping["box"] == [] and mapping["drawn"] == []


def test_a_picture_in_a_table_over_two_pages_is_not_placed_by_what_follows_the_table():
    table = Block(block_id="table", type=BlockType.TABLE, page_idx=0, reading_order=0, payload={
        "table_body": "<table><tr><td>Distinctive amount</td><td>Revenue 100</td></tr></table>"})
    blocks = [table, picture("icon", 1, parent_table_block_id="table"), text("after", "Following paragraph", 2)]

    mapping, details = locate_word_blocks(blocks, ["distinctiveamount", "revenue100followingparagraph"])

    assert mapping["table"] == [0, 1]
    assert mapping["icon"] == []
    assert details["icon"]["page_interval"] == [0, 1]


def _inventory(tmp_path, mapping):
    inventory = SourceInventory.__new__(SourceInventory)
    inventory.directory, inventory.word_images, inventory.mapping_details = tmp_path, {}, {}
    inventory.mapping = dict(mapping)
    return inventory


def _in_cell(bid, row, column, order=0):
    return picture(bid, order, parent_table_block_id="table", image_sha256=bid,
                   cell_path=[{"table_index": 0, "row": row, "column": column}])


def test_a_picture_in_a_table_over_two_pages_is_on_the_page_of_the_pictures_in_its_row(tmp_path):
    inventory = _inventory(tmp_path, {"table": [4, 5], "left": [4], "right": [4], "icon": [], "below": [5], "alone": []})
    blocks = [_in_cell("left", 0, 0), _in_cell("right", 0, 1), _in_cell("icon", 0, 3), _in_cell("below", 6, 0),
              _in_cell("alone", 3, 0)]

    inventory.place_pictures_in_tables(blocks)

    assert inventory.mapping["icon"] == [4]
    assert inventory.mapping_details["icon"]["method"] == "table_row_pictures"
    assert inventory.mapping_details["icon"]["anchor_block_ids"] == ["left", "right"]
    # A row none of whose pictures has a page says nothing.
    assert inventory.mapping["alone"] == []


def test_pictures_of_one_row_found_on_two_pages_place_no_other_picture_of_the_row(tmp_path):
    inventory = _inventory(tmp_path, {"table": [4, 5], "left": [4], "right": [5], "icon": []})

    inventory.place_pictures_in_tables([_in_cell("left", 0, 0), _in_cell("right", 0, 1), _in_cell("icon", 0, 3)])

    assert inventory.mapping["icon"] == []


def test_a_picture_in_a_table_inside_a_cell_follows_only_pictures_of_that_inner_row(tmp_path):
    inventory = _inventory(tmp_path, {"table": [4, 5], "outer": [5], "inner": [4], "icon": []})
    outer = _in_cell("outer", 0, 0)
    inner, icon = _in_cell("inner", 0, 0), _in_cell("icon", 0, 1)
    for block in (inner, icon):
        block.payload["word_source"]["cell_path"].insert(0, {"table_index": 0, "row": 0, "column": 2})

    inventory.place_pictures_in_tables([outer, inner, icon])

    assert inventory.mapping["icon"] == [4]


def _layout_table(bid, body="<table><tr><td></td><td></td></tr></table>"):
    return Block(block_id=bid, type=BlockType.TABLE, page_idx=0, reading_order=0,
                 payload={"table_body": body, "word_source": {"source": "native_docx"}})


def test_a_table_holding_nothing_but_pictures_is_on_the_page_of_its_pictures(tmp_path):
    # A 2 x 2 table laying out four screenshots prints no word a page could be found by.
    inventory = _inventory(tmp_path, {"table": [], "left": [7], "right": [7]})

    inventory.place_pictures_in_tables([_layout_table("table"), _in_cell("left", 0, 0), _in_cell("right", 0, 1)])

    assert inventory.mapping["table"] == [7]
    assert inventory.mapping_details["table"]["method"] == "cell_pictures"


def test_a_table_with_words_of_its_own_is_not_placed_by_its_pictures(tmp_path):
    inventory = _inventory(tmp_path, {"table": [], "left": [7]})
    table = _layout_table("table", "<table><tr><td>門市照片</td><td></td></tr></table>")

    inventory.place_pictures_in_tables([table, _in_cell("left", 0, 0)])

    assert inventory.mapping["table"] == []


def test_a_table_whose_pictures_are_on_pages_apart_is_not_placed_by_them(tmp_path):
    inventory = _inventory(tmp_path, {"table": [], "left": [7], "right": [9]})

    inventory.place_pictures_in_tables([_layout_table("table"), _in_cell("left", 0, 0), _in_cell("right", 3, 0)])

    assert inventory.mapping["table"] == []
