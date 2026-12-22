"""A form field is "required" only where the form says so.

The requirement used to be guessed from the field's name: 姓名, 申請日期, name,
address and signature were "required", everything else "situational". USCIS
G-1145 marks nothing as required and states that the information is voluntary;
its delivery said four of five fields were required.
"""

import json

import pytest

from app.config import PipelineConfig
from app.models.document_ir import Block, BlockType, DocumentIR, EngineInfo, PageInfo, SourceInfo
from app.pipeline.semantic.normalizer import normalize_fields, requirement_mark
from app.pipeline.stages.package import PackageStage


@pytest.mark.parametrize(
    "name",
    ["姓名", "申請人", "申請日期", "出差人簽章", "Applicant Full Last Name", "Email Address", "Signature",
     "備註", "銀行帳號", "□ 國內出差", "Required Supporting Documents"],
)
def test_a_name_alone_says_nothing_about_being_required(name):
    assert requirement_mark(name) == ""
    for field in normalize_fields([{"name": name}]):
        assert field.requirement == "" and field.required is False


@pytest.mark.parametrize(
    ("name", "evidence", "expected"),
    [
        ("姓名（必填）", "", "required"),
        ("姓名", "姓名（必填）", "required"),
        ("Email", "Email (required)", "required"),
        ("電話", "電話（選填）", "optional"),
        ("傳真", "傳真（非必填）", "optional"),
        ("Phone", "Phone (optional)", "optional"),
        ("Spouse name", "Spouse name (if applicable)", "conditional"),
        ("*姓名", "", "starred"),
        ("Email", "Email*", "starred"),
    ],
)
def test_the_mark_beside_the_field_decides(name, evidence, expected):
    assert requirement_mark(name, evidence) == expected


def test_a_mark_belongs_to_the_field_it_stands_beside():
    row = "姓名 電話（必填） 地址"
    assert requirement_mark("電話", row) == "required"
    assert requirement_mark("姓名", row) == ""
    assert requirement_mark("地址", row) == ""


def test_a_model_claiming_required_needs_the_mark_in_its_evidence():
    fields = normalize_fields([
        {"name": "姓名", "required": True, "evidence_text": "姓名"},
        {"name": "聯絡電話", "required": True, "evidence_text": "聯絡電話（必填）"},
    ])
    assert [(f.name, f.required) for f in fields] == [("姓名", False), ("聯絡電話", True)]


def _form(lines, name="visit-form.pdf"):
    return DocumentIR(
        doc_id="doc", run_id="run", page_kind="physical",
        source=SourceInfo(path=name, ext="pdf", sha256="source", size_bytes=1),
        engine=EngineInfo(backend="pipeline", method="auto"), pages=[PageInfo(page_idx=0)],
        blocks=[Block(block_id=f"b{i}", type=BlockType.TEXT, page_idx=0, reading_order=i,
                      bbox_norm=[50, 50 + 40 * i, 900, 80 + 40 * i], payload={"text": line})
                for i, line in enumerate(lines)],
    )


async def _documents(tmp_path, ir):
    outputs = tmp_path / "run/outputs"
    outputs.mkdir(parents=True)
    (outputs / "enrichments.jsonl").write_text("")
    config = PipelineConfig()
    config.enrich.enable_vlm = False
    config.package.enable_semantic_repair = False
    cache = tmp_path / "parse"
    cache.mkdir()
    result = await PackageStage(config).run("doc", "run", ir, tmp_path / "run", parse_cache_path=cache)
    assert result.success, result.error
    records = outputs / "structured_records.jsonl"
    return ("\n".join(p.read_text() for p in sorted((outputs / "documents").glob("*.md"))),
            [json.loads(line) for line in records.read_text().splitlines()] if records.exists() else [])


@pytest.mark.asyncio
async def test_delivered_form_says_required_only_for_the_marked_field(tmp_path):
    text, records = await _documents(tmp_path, _form([
        "出差申請單", "申請人：", "申請單位：", "申請日期（必填）：", "出差事由：", "起始地點：", "到達地點：",
        "金額：", "合計：", "單位主管：", "簽章："]))
    fields = {r["field_name"]: r for r in records if r.get("content_type") == "form_field"}
    assert fields, "the page is still read as a form"
    assert [name for name, r in fields.items() if r["required"]] == ["申請日期（必填）"]
    for guess in ("依情境填寫", "條件填寫", "條件欄位", "不應一律視為必填", "選填"):
        assert guess not in text
    assert "申請日期（必填）(必填, date)" in text


@pytest.mark.asyncio
async def test_delivered_english_form_without_marks_never_says_required(tmp_path):
    text, _ = await _documents(tmp_path, _form([
        "Request form", "Applicant Last Name:", "Applicant First Name:", "Email Address:", "Phone:",
        "Date signed:", "Signature:", "DISCLOSURE: The information you provide is voluntary."]))
    assert "Applicant Last Name" in text
    for guess in ("required", "situational", "conditional"):
        assert guess not in text.lower()


@pytest.mark.asyncio
async def test_a_guide_page_that_mentions_accounts_and_addresses_is_not_a_form(tmp_path):
    text, records = await _documents(tmp_path, _form([
        "2. Click the “Login” button under the Vendor Account Setup and Updates header. (Note: Do not click on "
        "the “Claim/Invoice Status” Login button as it will direct you to another part of the portal.)",
        "The Vendor File Form has 5 specific sections – Tax ID Information, Payee Information, Address/Bank "
        "Information, Add Authorized Representative Contact/s, and Review.",
        "To track your progress, the form highlights the stage you are in. Request access with your name, "
        "phone and email."], name="portal-guide.pdf"))
    assert not [r for r in records if r.get("content_type") == "form_field"]
    assert "Form Fields" not in text
    assert "Address/Bank Information" in text
