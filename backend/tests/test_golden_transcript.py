"""Golden evaluation against a hand-typed transcript and a diagram's own edges.

Fact tokens say whether forty chosen words survived. They cannot see a changed
character in a line nobody listed, or a branch hung under the wrong parent.
"""

import json
from pathlib import Path

import pytest

from app.eval.golden import (
    GoldenDoc,
    GoldenExpectations,
    GoldenManifest,
    load_manifest,
    render_markdown,
    score_run,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
GOLDEN_MANIFEST_DIR = BACKEND_DIR / "examples" / "eval" / "golden"


def manifest(**expectations) -> GoldenManifest:
    return GoldenManifest(
        doc=GoldenDoc(name="doc", source_pdf="/tmp/doc.pdf"),
        expectations=GoldenExpectations(**expectations),
    )


def outputs(tmp_path: Path, text: str) -> Path:
    documents = tmp_path / "outputs" / "documents"
    documents.mkdir(parents=True)
    (documents / "main.md").write_text(text, encoding="utf-8")
    return tmp_path / "outputs"


def test_every_line_present_scores_zero_errors(tmp_path):
    report = score_run(
        manifest(transcript=["雇主應設置申訴管道", "Form G-1145"]),
        outputs(tmp_path, "# 標題\n\n**雇主應設置申訴管道**\n\nForm  G-1145\n"),
    )
    assert report.transcript.exact_lines == 2
    assert report.transcript.char_errors == 0
    assert report.transcript.damaged == []


def test_one_changed_character_is_counted_and_named(tmp_path):
    report = score_run(
        manifest(transcript=["雇主應設置申訴管道"]), outputs(tmp_path, "僱主應設置申訴管道")
    )
    assert report.transcript.exact_lines == 0
    assert report.transcript.char_errors == 1
    assert report.transcript.total_chars == 9
    assert report.transcript.damaged == [{"line": "雇主應設置申訴管道", "errors": 1}]


def test_an_absent_line_costs_its_whole_length(tmp_path):
    report = score_run(manifest(transcript=["甲乙丙丁"]), outputs(tmp_path, "完全無關"))
    assert report.transcript.char_errors == 4


def test_a_line_is_never_stitched_together_from_two_documents(tmp_path):
    run = outputs(tmp_path, "前半段文字")
    (run / "documents" / "part.md").write_text("後半段文字", encoding="utf-8")
    report = score_run(manifest(transcript=["前半段文字後半段文字"]), run)
    assert report.transcript.exact_lines == 0


def test_diagram_edges_are_read_from_delivered_paths(tmp_path):
    run = outputs(
        tmp_path,
        "- 判斷法律（依身分） > 防治法 > 機關人員\n- 判斷法律 > 工作法 > 學校人員\n",
    )
    report = score_run(
        manifest(
            required_edges=[["判斷法律", "防治法"], ["防治法", "機關人員"], ["防治法", "學校人員"]],
            forbidden_edges=[["工作法", "學校人員"], ["工作法", "機關人員"]],
        ),
        run,
    )
    assert report.edges.required == 3
    assert report.edges.found == 2
    assert report.edges.missing == [["防治法", "學校人員"]]
    assert report.edges.forbidden_present == [["工作法", "學校人員"]]


def test_a_node_whose_name_merely_contains_the_label_is_another_node(tmp_path):
    report = score_run(
        manifest(required_edges=[["工作法", "啟動調查"]]),
        outputs(tmp_path, "- 非屬工作法適用對象時 > 啟動調查\n"),
    )
    assert report.edges.found == 0


def test_transcript_file_is_resolved_next_to_the_manifest(tmp_path):
    (tmp_path / "doc.txt").write_text("# page 1\n第一行\n\n第二行\n", encoding="utf-8")
    path = tmp_path / "doc.golden.json"
    path.write_text(
        json.dumps(
            {
                "doc": {"name": "doc", "source_pdf": "/tmp/doc.pdf"},
                "expectations": {"transcript_file": "doc.txt"},
            }
        ),
        encoding="utf-8",
    )
    assert load_manifest(path).expectations.transcript == ["第一行", "第二行"]


def test_a_missing_transcript_file_is_an_error_not_a_perfect_score(tmp_path):
    path = tmp_path / "doc.golden.json"
    path.write_text(
        json.dumps(
            {
                "doc": {"name": "doc", "source_pdf": "/tmp/doc.pdf"},
                "expectations": {"transcript_file": "gone.txt"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        load_manifest(path)


def test_report_shows_transcript_and_edges(tmp_path):
    text = render_markdown(
        score_run(
            manifest(transcript=["雇主"], required_edges=[["甲", "乙"]]), outputs(tmp_path, "僱主")
        )
    )
    assert "| transcript lines | 0/1" in text
    assert "| transcript character errors | 1/2" in text
    assert "| diagram edges | 0/1" in text
    assert "雇主" in text


def test_the_four_public_demos_ship_a_transcript():
    shipped = {
        path.name.removesuffix(".golden.json"): load_manifest(path)
        for path in GOLDEN_MANIFEST_DIR.glob("*.golden.json")
    }
    for name in ("demo-treasury", "demo-flowchart", "demo-g1145", "demo-va"):
        assert len(shipped[name].expectations.transcript) >= 20, name
    assert len(shipped["demo-flowchart"].expectations.required_edges) >= 15
    assert "required" in " ".join(shipped["demo-g1145"].expectations.must_not_include)
