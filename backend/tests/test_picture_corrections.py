"""What two other readers read otherwise is written into the stored drafts, once, with a record.

Run of 2026-12-23: the second reading and PaddleOCR agreed against the draft on 54 lines of 62
pictures. They were used only to hold the pictures back; 29 repairs in 111 minutes changed none.
"""
import json

from app.models.document_ir import Block, BlockType
from app.pipeline.picture_corrections import (
    DRAFT,
    PRINTED,
    REPORT,
    correct_drafts,
    document_wording,
)
from app.pipeline.picture_votes import NOT_READ_BY_OCR

POSTER = ["晴空茶坊 桂花鳥龍", "週年慶全館八折"]


def _record(block_id="b7", lettering=POSTER, **output):
    return {"block_id": block_id, "kind": "figure_description", "model": "drafter", "input": {"asset_path": "a.png"},
            "output": {"semantic_caption": "晴空茶坊 桂花鳥龍的週年慶海報", "all_text": list(lettering), "facts": [],
                       "keywords": ["桂花鳥龍"], **output}}


def _outputs(tmp_path, *records):
    (tmp_path / "enrichments.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    return tmp_path


def _stored(outputs):
    return [json.loads(line) for line in (outputs / "enrichments.jsonl").read_text().splitlines()]


READ = {"b7": "晴空茶坊 桂花烏龍\n週年慶全館八折"}
OCR = {"b7": ["晴空茶坊 桂花烏龍", "週年慶全館八折"]}


def test_wording_both_others_read_is_written_into_the_stored_draft(tmp_path):
    outputs = _outputs(tmp_path, _record())

    report = correct_drafts(outputs, READ, OCR)

    record = _stored(outputs)[0]
    assert record["output"]["all_text"] == ["晴空茶坊 桂花烏龍", "週年慶全館八折"]
    assert record["output"]["semantic_caption"] == "晴空茶坊 桂花烏龍的週年慶海報"
    assert report["changed"] == ["b7"]


def test_the_draft_as_first_written_is_kept_beside_the_corrected_one(tmp_path):
    outputs = _outputs(tmp_path, _record())

    correct_drafts(outputs, READ, OCR)

    assert _stored(outputs)[0][DRAFT] == _record()["output"]


def test_every_change_is_listed_with_what_each_reader_read(tmp_path):
    outputs = _outputs(tmp_path, _record())

    correct_drafts(outputs, READ, OCR)

    report = json.loads((outputs / REPORT).read_text())
    change = report["pictures"]["b7"]["corrections"][0]
    assert (change["field"], change["drafted_line"], change["corrected_line"]) == (
        "all_text", "晴空茶坊 桂花鳥龍", "晴空茶坊 桂花烏龍")
    assert change["second_reading"] and change["ocr"]
    assert report["summary"] == {"pictures_read": 1, "pictures_changed": 1, "corrections": 3, "lines_added": 0,
                                 "lines_printed": 0, "differences_kept": 0}


def test_applying_again_changes_nothing_and_reports_the_same(tmp_path):
    outputs = _outputs(tmp_path, _record())
    correct_drafts(outputs, READ, OCR)
    stored, reported = (outputs / "enrichments.jsonl").read_bytes(), (outputs / REPORT).read_bytes()

    report = correct_drafts(outputs, READ, OCR)

    assert report["changed"] == []
    assert (outputs / "enrichments.jsonl").read_bytes() == stored
    assert (outputs / REPORT).read_bytes() == reported


def test_a_picture_one_of_the_others_did_not_read_is_left_as_drafted(tmp_path):
    outputs = _outputs(tmp_path, _record())
    before = (outputs / "enrichments.jsonl").read_bytes()

    assert correct_drafts(outputs, READ, {})["changed"] == []
    assert correct_drafts(outputs, {}, OCR)["changed"] == []
    assert correct_drafts(outputs, {"b7": ""}, OCR)["changed"] == []
    assert (outputs / "enrichments.jsonl").read_bytes() == before


def test_a_draft_the_others_agree_with_gets_no_second_copy(tmp_path):
    outputs = _outputs(tmp_path, _record(lettering=["晴空茶坊 桂花烏龍", "週年慶全館八折"]))
    before = (outputs / "enrichments.jsonl").read_bytes()

    report = correct_drafts(outputs, READ, OCR)

    assert report["changed"] == [] and report["pictures"] == {}
    assert (outputs / "enrichments.jsonl").read_bytes() == before


def test_other_pictures_and_everything_else_stored_stay_as_they_were(tmp_path):
    other = _record("b9", ["雲朵水餃 買一送一"])
    outputs = _outputs(tmp_path, other, _record())

    correct_drafts(outputs, READ, OCR)

    first, second = _stored(outputs)
    assert first == other
    assert {key: second[key] for key in ("block_id", "kind", "model", "input")} == {
        key: _record()[key] for key in ("block_id", "kind", "model", "input")}


def test_a_difference_left_as_drafted_is_reported_with_its_reason(tmp_path):
    outputs = _outputs(tmp_path, _record())

    report = correct_drafts(outputs, READ, {"b7": ["晴空茶坊 桂花鳥龍", "週年慶全館八折"]})

    assert report["changed"] == []
    kept = report["pictures"]["b7"]["kept"]
    assert [(k["drafted_line"], k["why"]) for k in kept] == [("晴空茶坊 桂花鳥龍", NOT_READ_BY_OCR)]
    assert report["summary"]["differences_kept"] == 1


def test_a_line_both_others_read_and_the_draft_lacks_is_added_and_counted(tmp_path):
    outputs = _outputs(tmp_path, _record(lettering=["晴空茶坊 桂花烏龍"]))

    report = correct_drafts(outputs, READ, OCR)

    assert _stored(outputs)[0]["output"]["all_text"] == ["晴空茶坊 桂花烏龍", "週年慶全館八折"]
    assert report["summary"]["lines_added"] == 1


# A picture its page draws as text (a slide kept as a drawing) has its lettering printed there:
# what the page prints inside the picture and the draft lacks is the picture's too.
CREDIT = "版權所有 北辰測試所"
AGREED = ["晴空茶坊 桂花烏龍", "週年慶全館八折"]


def test_a_line_the_page_prints_inside_a_picture_is_added_to_its_lettering_as_printed(tmp_path):
    outputs = _outputs(tmp_path, _record())

    report = correct_drafts(outputs, READ, OCR, printed={"b7": [CREDIT]})

    record = _stored(outputs)[0]
    assert record["output"]["all_text"] == [*AGREED, CREDIT]
    assert record[DRAFT] == _record()["output"] and record[PRINTED] == [CREDIT]
    assert report["changed"] == ["b7"] and report["pictures"]["b7"]["printed"] == [CREDIT]
    assert report["summary"]["lines_printed"] == 1


def test_a_printed_line_the_lettering_holds_is_not_added_a_second_time(tmp_path):
    outputs = _outputs(tmp_path, _record(lettering=AGREED))
    before = (outputs / "enrichments.jsonl").read_bytes()

    report = correct_drafts(outputs, READ, OCR, printed={"b7": ["週年慶全館八折", "晴空茶坊桂花烏龍", "全館八折", "！"]})

    assert report["changed"] == [] and report["pictures"] == {}
    assert (outputs / "enrichments.jsonl").read_bytes() == before


def test_a_printed_line_both_other_readers_read_too_is_added_once(tmp_path):
    outputs = _outputs(tmp_path, _record(lettering=AGREED[:1]))

    report = correct_drafts(outputs, READ, OCR, printed={"b7": ["週年慶全館八折"]})

    assert _stored(outputs)[0]["output"]["all_text"] == AGREED and PRINTED not in _stored(outputs)[0]
    assert report["summary"]["lines_added"] == 1 and report["summary"]["lines_printed"] == 0


def test_printed_lines_are_added_to_a_picture_no_other_reader_read(tmp_path):
    outputs = _outputs(tmp_path, _record())

    report = correct_drafts(outputs, {}, {}, printed={"b7": [CREDIT, CREDIT]})

    record = _stored(outputs)[0]
    assert record["output"]["all_text"] == [*POSTER, CREDIT] and record[DRAFT] == _record()["output"]
    assert report["summary"] == {"pictures_read": 0, "pictures_changed": 1, "corrections": 0, "lines_added": 0,
                                 "lines_printed": 1, "differences_kept": 0}


def test_a_printed_line_found_when_nobody_else_reads_the_picture_keeps_what_was_corrected_before(tmp_path):
    outputs = _outputs(tmp_path, _record())
    correct_drafts(outputs, READ, OCR)

    correct_drafts(outputs, {}, {}, printed={"b7": [CREDIT]})

    record = _stored(outputs)[0]
    assert record["output"]["all_text"] == [*AGREED, CREDIT] and record[DRAFT] == _record()["output"]


def test_printed_lines_stay_when_the_drafts_are_corrected_again_without_them(tmp_path):
    outputs = _outputs(tmp_path, _record(), _record("b9", ["雲朵水餃 買一送一"]))
    correct_drafts(outputs, READ, OCR, printed={"b7": [CREDIT], "b9": ["每日限量"]})
    stored, reported = (outputs / "enrichments.jsonl").read_bytes(), (outputs / REPORT).read_bytes()

    report = correct_drafts(outputs, READ, OCR)

    assert report["changed"] == [] and report["summary"]["lines_printed"] == 2
    assert (outputs / "enrichments.jsonl").read_bytes() == stored
    assert (outputs / REPORT).read_bytes() == reported


def test_the_same_printed_line_given_again_changes_nothing(tmp_path):
    outputs = _outputs(tmp_path, _record())
    correct_drafts(outputs, READ, OCR, printed={"b7": [CREDIT]})
    stored = (outputs / "enrichments.jsonl").read_bytes()

    report = correct_drafts(outputs, READ, OCR, printed={"b7": [CREDIT]})

    assert report["changed"] == [] and report["pictures"]["b7"]["printed"] == [CREDIT]
    assert (outputs / "enrichments.jsonl").read_bytes() == stored


def test_another_printed_line_found_later_joins_the_first(tmp_path):
    outputs = _outputs(tmp_path, _record())
    correct_drafts(outputs, READ, OCR, printed={"b7": [CREDIT]})

    report = correct_drafts(outputs, READ, OCR, printed={"b7": ["每日限量"]})

    assert _stored(outputs)[0]["output"]["all_text"] == [*AGREED, CREDIT, "每日限量"]
    assert report["changed"] == ["b7"] and report["pictures"]["b7"]["printed"] == [CREDIT, "每日限量"]


def test_without_stored_drafts_there_is_nothing_to_do(tmp_path):
    report = correct_drafts(tmp_path, READ, OCR)

    assert report["changed"] == [] and report["summary"]["pictures_read"] == 0


def test_the_documents_own_wording_is_its_text_and_table_cells_but_no_picture(tmp_path):
    def block(bid, kind, **payload):
        return Block(block_id=bid, type=kind, page_idx=0, reading_order=0, bbox_norm=[0, 0, 0, 0], payload=payload)
    blocks = [block("b0", BlockType.TEXT, text="一、品牌介紹"),
              block("b1", BlockType.TABLE, table_body="<table><tr><td>主力商品</td><td>桂花烏龍 &amp; 茶點</td></tr></table>"),
              block("b2", BlockType.IMAGE, img_path="a.png", caption="週年慶海報")]

    assert document_wording(blocks).splitlines() == ["一、品牌介紹", "主力商品", "桂花烏龍 & 茶點"]
