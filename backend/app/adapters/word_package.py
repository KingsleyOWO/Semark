"""Open a .docx whose text is intact although a picture is damaged or a part is very large.

Every reader of the file (parser, page view, picture evidence) opens it here, so all of
them see the same bytes for the same picture.
"""

import io
import zipfile
import zlib
from pathlib import Path
from typing import Any

import docx.oxml.parser as docx_xml
from docx import Document
from lxml import etree
from PIL import Image, ImageFile

# libxml2 refuses a text or attribute over 10 MB without huge_tree; entities stay unresolved
# and the size of a part is capped below, so a hostile file cannot expand without limit.
XML_PARSER = etree.XMLParser(resolve_entities=False, huge_tree=True)
MAX_XML_PART = 200_000_000
MEDIA = "word/media/"

docx_xml.oxml_parser = etree.XMLParser(remove_blank_text=True, resolve_entities=False, huge_tree=True)
docx_xml.oxml_parser.set_element_class_lookup(docx_xml.element_class_lookup)


def open_word(source: Path) -> Any:
    """python-docx's document of ``source``; raises for damaged text, not for a damaged picture."""
    return Document(readable_package(source)[0])


def readable_package(source: Path) -> tuple[Any, list[str]]:
    """``source``, or an in-memory copy holding what its damaged pictures still show; and their names."""
    with zipfile.ZipFile(source) as archive:
        if any(info.filename.endswith(".xml") and info.file_size > MAX_XML_PART for info in archive.infolist()):
            raise ValueError("Word document has a text part over the size limit")
        salvaged = {}
        for info in archive.infolist():
            if info.filename.startswith(MEDIA):
                try:
                    archive.read(info)
                except (zipfile.BadZipFile, zlib.error, EOFError):
                    salvaged[info.filename] = _readable_part(_stored_bytes(archive, info))
        if not salvaged:
            return source, []
        copy = io.BytesIO()
        with zipfile.ZipFile(copy, "w", zipfile.ZIP_STORED) as target:
            for info in archive.infolist():
                target.writestr(info.filename, salvaged[info.filename] if info.filename in salvaged
                                else archive.read(info))
    copy.seek(0)
    return copy, sorted(salvaged)


def _stored_bytes(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """What the member holds up to the damage, without the checksum test that rejects all of it."""
    stream = archive.fp
    assert stream is not None
    stream.seek(info.header_offset + 26)
    name_length, extra_length = (int.from_bytes(stream.read(2), "little") for _ in range(2))
    stream.seek(info.header_offset + 30 + name_length + extra_length)
    data = stream.read(info.compress_size)
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type != zipfile.ZIP_DEFLATED:
        return b""
    inflate, out = zlib.decompressobj(-zlib.MAX_WBITS), bytearray()
    try:
        for start in range(0, len(data), 4096):
            out += inflate.decompress(data[start:start + 4096])
    except zlib.error:
        pass
    return bytes(out[:info.file_size])


def _readable_part(blob: bytes) -> bytes:
    """The picture as it is when it opens anyway, else the rows that still decode; b"" for none."""
    from app.adapters.metafile import open_picture

    try:
        open_picture(blob)
        return blob
    except Exception:  # Pillow raises SyntaxError, OSError, ValueError... for damaged data
        pass
    tolerant = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        image = Image.open(io.BytesIO(blob))
        image.load()
        image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
    except Exception:
        return b""
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = tolerant
    # Rows never decoded are left at zero, below the last one that was.
    box = image.getbbox() if image.mode == "RGB" else image.getchannel("A").getbbox()
    if not box:
        return b""
    out = io.BytesIO()
    image.crop((0, 0, image.width, box[3])).save(out, "PNG")
    return out.getvalue()
