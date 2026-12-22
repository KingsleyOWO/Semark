"""A Chinese address the model made out of an English one is not delivered (2026-12-22).

Of eight such sentences in a 44-report batch three named a district or a road that is not the
printed one. The printed address stays in the read lines. All names here are made up.
"""
from app.pipeline.stages.package import coerce_visual_vlm_output

READ = ["Certificate of Registration", "SAMPLE FOODS CO., LTD.",
        "No. 12, Sample Rd., Sample Dist., New Taipei City, TAIWAN, R.O.C.", "TEL 02-0000-0000"]


def cleaned(caption="", facts=(), read=READ):
    output = coerce_visual_vlm_output({"semantic_caption": caption, "facts": list(facts), "all_text": list(read)})
    assert output["all_text"] == list(read)
    return output["semantic_caption"], output["facts"]


def test_only_the_address_leaves_the_sentence():
    caption, facts = cleaned(
        "此圖為核發給「SAMPLE FOODS CO., LTD.」（範例食品，地址位於台灣新北市示範區）的註冊證書。證書列明範圍。",
        ["受證公司為 SAMPLE FOODS CO., LTD.，地址為台灣新北市範例區範例路12號（No. 12, Sample Rd., Sample Dist.）。",
         "聯絡資訊：新北市範例區範例路 12 號，電話 02-0000-0000。"])

    assert caption == "此圖為核發給「SAMPLE FOODS CO., LTD.」的註冊證書。證書列明範圍。"
    assert facts == ["受證公司為 SAMPLE FOODS CO., LTD.。", "聯絡資訊：電話 02-0000-0000。"]


def test_a_sentence_that_is_only_the_address_goes():
    assert cleaned(facts=["總公司地址位於新北市範例區範例路 12 號。", "證書類型為註冊證書。"])[1] == ["證書類型為註冊證書。"]


def test_an_address_printed_in_chinese_stays():
    read = ["範例食品股份有限公司", "新北市範例區範例路12號"]
    assert cleaned(facts=["地址為新北市範例區範例路12號。"], read=read)[1] == ["地址為新北市範例區範例路12號。"]


def test_an_address_the_read_lines_do_not_carry_stays():
    # The description is then the only place it is delivered.
    facts = ["受證單位位於台灣花蓮縣範例鄉（Sample Township, Hualien County 000）。"]
    assert cleaned(facts=facts, read=["SAMPLE FOODS CO., LTD."])[1] == facts


def test_a_clause_saying_something_the_read_lines_lack_stays():
    facts = ["地址為新北市範例區範例路 99 號。"]
    assert cleaned(facts=facts)[1] == facts


def test_words_that_only_look_like_an_address_stay():
    facts = ["可觸及多元市場區隔，並在台北市場推出。", "地圖以三種顏色區分台中市與高雄市的成長率。"]
    assert cleaned(facts=facts)[1] == facts
