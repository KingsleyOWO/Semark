"""A Word file with one damaged picture or a very large text part still gives its own text.

Two of 41 reports could not be opened (a picture with a wrong checksum, 27 MB of
document.xml) and were read from a PDF by OCR instead: their footers, contents lines and
dozens of characters came out wrong, where the file holds every character.
"""
import io
import json
import struct
import zipfile

import numpy as np
import pytest
from docx import Document
from PIL import Image

from app.adapters.metafile import drawable_word_copy
from app.adapters.word import parse_word_document
from app.adapters.word_package import open_word


def _noise_picture():
    pixels = np.random.default_rng(7).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    out.seek(0)
    return out


def _damage(path, member, at):
    """Flip one stored byte of ``member``, ``at`` of the way through it."""
    raw = io.BytesIO()
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(raw, "w", zipfile.ZIP_STORED) as output:
        for name in source.namelist():
            output.writestr(name, source.read(name))
    with zipfile.ZipFile(raw) as archive:
        info = archive.getinfo(member)
    data = bytearray(raw.getvalue())
    name_len, extra_len = struct.unpack_from("<HH", data, info.header_offset + 26)
    data[info.header_offset + 30 + name_len + extra_len + int(info.file_size * at)] ^= 0xFF
    path.write_bytes(data)


def _report(path, attribute=0):
    document = Document()
    document.add_paragraph("晴川拼圖年度成果")
    document.add_picture(_noise_picture())
    document.add_paragraph("結語：明年續辦")
    if attribute:
        document.element.body[0].set("payload", "A" * attribute)
    document.save(path)
    return path


def _items(result):
    return json.loads(result.content_list_path.read_text())


def test_a_damaged_picture_costs_only_the_unreadable_part_of_that_picture(tmp_path):
    path = _report(tmp_path / "a.docx")
    _damage(path, "word/media/image1.png", 0.5)
    with pytest.raises(zipfile.BadZipFile):
        zipfile.ZipFile(path).read("word/media/image1.png")

    result = parse_word_document(path, tmp_path / "out")

    assert result.success, result.error
    items = _items(result)
    assert [i["text"] for i in items if i["type"] == "text"] == ["晴川拼圖年度成果", "結語：明年續辦"]
    [picture] = [i for i in items if i["type"] == "image"]
    with Image.open(result.content_list_path.parent / picture["img_path"]) as image:
        image.load()
        assert image.width == 160 and 40 <= image.height < 120
    assert result.stats["damaged_pictures"] == ["word/media/image1.png"]


def test_every_reader_of_the_file_sees_the_same_picture(tmp_path):
    path = _report(tmp_path / "a.docx")
    _damage(path, "word/media/image1.png", 0.5)
    result = parse_word_document(path, tmp_path / "out")
    [picture] = [i for i in _items(result) if i["type"] == "image"]
    import hashlib
    part = open_word(path).part.related_parts[picture["metadata"]["rel_id"]]
    assert hashlib.sha256(part.blob).hexdigest() == picture["metadata"]["image_sha256"]


def test_a_picture_with_nothing_readable_is_reported_and_left_out(tmp_path):
    path = _report(tmp_path / "a.docx")
    _damage(path, "word/media/image1.png", 0.0)
    result = parse_word_document(path, tmp_path / "out")
    assert result.success, result.error
    assert [i["type"] for i in _items(result)] == ["text", "text"]
    assert result.stats["damaged_pictures"] == ["word/media/image1.png"]


def test_damaged_text_is_not_read_as_if_it_were_whole(tmp_path):
    path = _report(tmp_path / "a.docx")
    _damage(path, "word/document.xml", 0.5)
    result = parse_word_document(path, tmp_path / "out")
    assert not result.success
    assert "CRC" in result.error


def test_a_very_large_text_part_is_read(tmp_path):
    path = _report(tmp_path / "a.docx", attribute=11_000_000)
    result = parse_word_document(path, tmp_path / "out")
    assert result.success, result.error
    assert [i["text"] for i in _items(result) if i["type"] == "text"] == ["晴川拼圖年度成果", "結語：明年續辦"]
    assert result.stats["damaged_pictures"] == []


@pytest.mark.parametrize("fault", ["picture", "large"])
def test_the_page_view_can_be_drawn_from_the_same_file(tmp_path, fault):
    path = _report(tmp_path / "a.docx", attribute=11_000_000 if fault == "large" else 0)
    if fault == "picture":
        _damage(path, "word/media/image1.png", 0.5)
    copy = drawable_word_copy(path, tmp_path / "drawable")
    if fault == "large":
        assert copy is None  # nothing to change
    else:
        with zipfile.ZipFile(copy) as archive:
            assert archive.testzip() is None


def test_a_damaged_picture_is_named_in_the_quality_report():
    from app.pipeline.quality_gate import QualityGateResult, apply_parse_report
    gate = QualityGateResult(status="pass", score=1.0, stats={"auto_rag_ready": True})
    apply_parse_report(gate, {"parser": "native_docx", "damaged_pictures": ["word/media/image1.png"]}, "zh-TW")
    [issue] = gate.issues
    assert issue.code == "source_picture_damaged"
    assert issue.evidence == {"pictures": ["word/media/image1.png"]}
    assert gate.status == "needs_review"
    assert gate.stats["auto_rag_ready"] is False
