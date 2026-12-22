"""A character that is already correct zh-TW is not "simplified".

opencc's s2t rewrites 范, 游, 余, 里, 娘, 雇 and dozens more, because each is the
simplified spelling of something else. In Taiwanese text they are surnames,
places and ordinary words. The old gate read any of them as evidence of
simplified text and then handed the whole string to s2tw.

Measured 2026-12 on 41 Taiwanese Word reports (42,437 paragraphs): 410
paragraphs changed, 485 characters, nearly all of them wrong (雇→僱 175 times,
娘→孃 36, 里→裡 18, 杰→傑 17).
"""

import pytest

from app.pipeline.stages.package import render_vlm_text
from app.pipeline.zh_text import to_taiwan_traditional

CORRECT = [
    "范經理", "游小姐", "余先生", "岳飛", "姜母鴨", "周杰倫", "郁小姐", "杰出青年",
    "娘家", "里長", "后里區", "皇后", "咸豐草", "雇主", "雇用員工", "斗六", "松山區",
    "問卷", "儀表板", "注意事項", "回收", "托運", "曲線", "山谷", "制度", "岩石",
    "搜尋", "發布", "系統", "聯繫窗口", "只有一隻", "干貝", "台灣", "板橋", "占比",
]


@pytest.mark.parametrize("text", CORRECT)
def test_correct_words_pass_through(text):
    assert to_taiwan_traditional(text) == text
    assert render_vlm_text(text) == text


@pytest.mark.parametrize("text", CORRECT)
def test_one_misread_glyph_beside_them_changes_only_itself(text):
    assert to_taiwan_traditional(f"{text}的税務說明") == f"{text}的稅務說明"


def test_a_single_misread_glyph_in_a_short_cell_does_not_condemn_its_neighbours():
    assert to_taiwan_traditional("雇主户籍") == "雇主戶籍"
    assert to_taiwan_traditional("游客户外") == "游客戶外"


def test_text_written_in_simplified_chinese_is_still_converted_as_a_whole():
    assert to_taiwan_traditional("这是一个测试，说明面包和头发的发展") == (
        "這是一個測試，說明麵包和頭髮的發展"
    )


def test_each_line_is_judged_on_its_own():
    assert to_taiwan_traditional("雇主应该设置申诉的联系窗口\n雇主應設置申訴管道") == (
        "僱主應該設置申訴的聯繫窗口\n雇主應設置申訴管道"
    )


def test_html_table_keeps_correct_cells_beside_a_misread_one():
    table = "<table><tr><td>范經理</td><td>税率</td><td>娘家</td></tr></table>"
    assert to_taiwan_traditional(table) == table.replace("税", "稅")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("公司网站的說明", "公司網站的說明"),
        ("手机的規格", "手機的規格"),
        ("身体保養", "身體保養"),
        ("苹果汁的標籤", "蘋果汁的標籤"),
        ("組織架构圖", "組織架構圖"),
        ("確认数据", "確認數據"),
    ],
)
def test_everyday_simplified_glyphs_convert_although_big5_lists_them_as_rare(text, expected):
    """机, 网 and 体 have a Big5 code as obscure characters. Nobody in Taiwan
    writes them; in this text they are the simplified forms."""
    assert to_taiwan_traditional(text) == expected


@pytest.mark.parametrize("text", ["涂小姐", "公厘", "人蔘雞湯", "覈實", "煙熏", "淡水區新庄"])
def test_rare_glyphs_that_taiwan_does_write_are_kept(text):
    assert to_taiwan_traditional(text) == text


@pytest.mark.parametrize(
    "text", ["畫面包含三個區塊", "西伯里品牌", "儀表板數據", "1頁問卷回答", "室內家具", "儲槽加注系統"]
)
def test_phrases_the_old_rule_broke_in_model_text(text):
    assert to_taiwan_traditional(f"{text}（税）") == f"{text}（稅）"
