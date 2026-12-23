"""What a confirmed picture was checked with, in place of one word for everything (2026-12-22).

Of 29 pictures labelled verified and compared with their sources by hand, 4 carried a real error:
the label said the same whether a second reading had matched every line or a model had merely
found nothing to object to.
"""
import json

import pytest

from app.pipeline.document_review import DocumentReview
from app.pipeline.final_delivery import finalize_delivery
from app.pipeline.review_policy import picture_evidence
from tests.test_autonomous_delivery import _split_picture_fixture
from tests.test_document_review import config


def page(text, complete=True, kind="transcription", adjudications=()):
    return {"word_image_readings": {"pic": {"complete": complete, "kind": kind, "text": text}},
            "line_adjudications": {"pic": list(adjudications)}}


def test_lettering_that_matches_a_second_reading_both_ways_says_so():
    record = page("Herbal Balm\n60 g")
    assert picture_evidence([record], {"pic"}, "A sachet.\nHerbal Balm 60g", ["Herbal Balm", "60g"]) == "second_reading"


@pytest.mark.parametrize("record, read", [
    (page("Herbal Balm\n60g\nMade in Tainan"), ["Herbal Balm", "60g"]),   # read again, not delivered
    (page("Herbal Balm"), ["Herbal Balm", "60g"]),                          # delivered, not read again
    (page("Herbal Balm\n60g", complete=False), ["Herbal Balm", "60g"]),
    (page("A sachet", kind="description"), ["Herbal Balm", "60g"]),
    (page("", True), []),                                                   # no lettering to agree on
    ({}, ["Herbal Balm", "60g"]),
])
def test_anything_less_is_only_the_page_review(record, read):
    assert picture_evidence([record], {"pic"}, "\n".join(read), read) == "page_review"


def test_a_line_ocr_settled_for_the_delivery_agrees():
    record = page("Herbal Balm\n80g", adjudications=[{"reading_line": "80g", "verdict": "delivery",
                                                      "delivered_line": "60g"}])
    assert picture_evidence([record], {"pic"}, "Herbal Balm\n60g", ["Herbal Balm", "60g"]) == "second_reading"


async def _deliver(tmp_path, *, image_type=None, reading=None):
    ir, source, model = _split_picture_fixture(tmp_path, "verified", ["Herbal Balm", "60g"])
    outputs = tmp_path / "outputs"
    if image_type:
        record = json.loads((outputs / "assets_index.jsonl").read_text())
        (outputs / "assets_index.jsonl").write_text(json.dumps({**record, "image_type": image_type}))
    ir, _ = await DocumentReview(config(), model, model).run(ir, tmp_path, source_path=source)
    if reading:
        coverage = json.loads((outputs / "review_coverage.json").read_text())
        coverage["pages"][0].update(page(reading))
        (outputs / "review_coverage.json").write_text(json.dumps(coverage))
    finalize_delivery(ir, tmp_path, config())
    report = json.loads((outputs / "processing_report.json").read_text())
    index = json.loads((outputs / "documents_index.json").read_text())
    return ((outputs / "delivery.md").read_text(), {b["block_id"]: b for b in report["blocks"]},
            {e["document_id"]: e for e in index})


@pytest.mark.asyncio
async def test_the_reading_copy_the_report_and_the_index_name_the_evidence(tmp_path):
    delivery, blocks, index = await _deliver(tmp_path)

    assert "[Image content: automatic reading; no error found against the source page]\nA paper sachet" in delivery
    assert blocks["pic"]["evidence"] == "page_review" and blocks["pic"]["image_label"] == "verified"
    assert blocks["b0"]["evidence"] == "page_review"
    assert index["fig0000"]["review_status"] == "verified" and index["fig0000"]["review_evidence"] == "page_review"


@pytest.mark.asyncio
async def test_a_flowchart_never_claims_its_connections_were_checked(tmp_path):
    # A demo flowchart passed review with two branches under the wrong law.
    delivery, _, _ = await _deliver(tmp_path, image_type="flowchart")

    assert ("[Image content: automatic reading; no error found against the source page; "
            "check its connections against the original]\n") in delivery


def test_the_labels_exist_in_both_languages_for_every_evidence():
    from app.pipeline.autonomous_delivery import IMAGE_LABELS

    assert {name: set(labels) for name, labels in IMAGE_LABELS.items()} == {
        "zh-TW": {"lettering_match", "lettering_partial", "second_reading", "page_review", "unverified", "connections"},
        "en": {"lettering_match", "lettering_partial", "second_reading", "page_review", "unverified", "connections"}}
    assert not any("已核對" in label.replace("未核對", "") for label in IMAGE_LABELS["zh-TW"].values())
