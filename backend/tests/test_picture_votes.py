"""A picture has three readers; where the other two agree against the draft, the draft is corrected.

Review of one 61-page report (2026-12-23): the repair loop tried 29 pictures in 111 minutes and
kept none, because a repaired picture had to pass a whole new audit. The review had by then
already recorded 54 lines on which its blind reading and PaddleOCR read the same wording and the
draft another; they were used only to hold the page. Here that agreement is written into the
draft, and anything only one reader says changes nothing.
"""
import pytest

from app.pipeline.picture_votes import judge_lettering, reconcile


def draft(all_text=(), structured="", caption="", facts=(), keywords=()):
    return {"semantic_caption": caption, "image_type": "other", "structured_content": structured,
            "all_text": list(all_text), "facts": list(facts), "keywords": list(keywords)}


def lettering(result):
    return result["output"]["all_text"]


def test_a_character_both_other_readers_read_otherwise_is_corrected():
    result = reconcile(draft(["雲朵水餉哪裡買？", "晴諾米守護你"]), "雲朵水餃哪裡買？\n晴諾米守護你",
                       ["雲朵水餃", "哪裡買？", "晴諾米守護你"])

    assert lettering(result) == ["雲朵水餃哪裡買？", "晴諾米守護你"]
    assert [(c["drafted"], c["read"]) for c in result["corrections"]] == [("餉", "餃")]


def test_the_same_misreading_is_corrected_wherever_the_draft_repeats_it():
    result = reconcile(
        draft(["雲朵水餉哪裡買？"], structured="- 標題：雲朵水餉哪裡買？\n- 右側為產品盒", caption="標題為「雲朵水餉哪裡買？」的廣告圖",
              facts=["廣告標題為「雲朵水餉哪裡買？」，右側為產品盒。"], keywords=["水餉", "產品盒"]),
        "雲朵水餃哪裡買？", ["雲朵水餃哪裡買？"])

    output = result["output"]
    assert "水餉" not in str(output)
    assert output["structured_content"] == "- 標題：雲朵水餃哪裡買？\n- 右側為產品盒"
    assert output["semantic_caption"] == "標題為「雲朵水餃哪裡買？」的廣告圖"
    assert output["keywords"] == ["水餃", "產品盒"]


def test_the_draft_given_is_left_as_it_was():
    given = draft(["雲朵水餉哪裡買？"])

    reconcile(given, "雲朵水餃哪裡買？", ["雲朵水餃哪裡買？"])

    assert given["all_text"] == ["雲朵水餉哪裡買？"]


@pytest.mark.parametrize("ocr", [[], ["雲朵水[?]哪裡買"], ["另一行字"]])
def test_the_second_reading_alone_changes_nothing(ocr):
    result = reconcile(draft(["雲朵水餉哪裡買？"]), "雲朵水餃哪裡買？", ocr)

    assert lettering(result) == ["雲朵水餉哪裡買？"]
    assert result["corrections"] == []


def test_wording_ocr_reads_as_drafted_stays():
    """The second reading "corrected" a slide's 「Alphabet Samles」, the author's own typo."""
    result = reconcile(draft(["Alphabet Samles", "把散落的片刻，拼成完整的週末"]),
                       "Alphabet Samples\n把散落的片刻時光，拼成完整的週末",
                       ["Alphabet Samles", "把散落的片刻，拼成完整的週末"])

    assert lettering(result) == ["Alphabet Samles", "把散落的片刻，拼成完整的週末"]


def test_three_different_readings_change_nothing():
    result = reconcile(draft(["園區裡住著各種小精露"]), "園區裡住著各種小精霧", ["園區裡住著各種小精靈"])

    assert lettering(result) == ["園區裡住著各種小精露"]


def test_a_character_the_draft_left_out_is_put_in():
    result = reconcile(draft(["門市年成長率82%"]), "門市年成長率約82%", ["門市年成長率約82%"])

    assert lettering(result) == ["門市年成長率約82%"]


def test_a_word_the_draft_added_goes_when_ocr_reads_the_stretch_in_one_line():
    result = reconcile(draft(["趁早預約幫助長輩打好基礎！"]), "趁早預約幫長輩打好基礎！", ["趁早預約幫長輩打好基礎！"])

    assert lettering(result) == ["趁早預約幫長輩打好基礎！"]


def test_a_word_is_not_removed_where_ocr_broke_its_line():
    """A sign printed in place of a character is read by neither OCR nor the second reading: the
    campaign 「晴空轉轉樂」 printed a note for 樂, and both others read 「轉轉」 then 「活動」."""
    result = reconcile(draft(["一起參加晴空轉轉樂活動，抽出幸運兒"]), "一起參加晴空轉轉🎵活動，抽出幸運兒",
                       ["一起參加晴空轉轉", "活動，抽出幸運兒"])

    assert lettering(result) == ["一起參加晴空轉轉樂活動，抽出幸運兒"]
    assert result["corrections"] == []


def test_a_spot_the_draft_could_not_read_is_filled():
    result = reconcile(draft(["名額有限，[?]刻報名"]), "名額有限，立刻報名", ["名額有限，立刻報名"])

    assert lettering(result) == ["名額有限，立刻報名"]


def test_a_spot_the_draft_could_not_read_is_not_taken_away():
    result = reconcile(draft(["名額有限，[?]立刻報名"]), "名額有限，立刻報名", ["名額有限，立刻報名"])

    assert lettering(result) == ["名額有限，[?]立刻報名"]


def test_print_the_second_reading_wraps_is_matched_as_one_stretch():
    drafted = "邀請你成為晴諾米官方帳號好友，一起蒐集園區的戮章，有機會獲得野餐墊！"
    result = reconcile(draft([drafted]),
                       "邀請你成為晴諾米官方\n帳號好友，一起蒐集園區\n的戳章，有機會獲得\n野餐墊！",
                       ["邀請你成為晴諾米官方帳號好友，一起蒐集", "園區的戳章，有機會獲得野餐墊！"])

    assert lettering(result) == [drafted.replace("戮", "戳")]


def test_a_mark_the_draft_put_before_a_line_is_kept():
    result = reconcile(draft(["上一行的結尾", "❶早晨精神飽滿，我們要把握這段時光"]),
                       "上一行的結尾\n早晨精神飽滿，我們更要把握這段時光",
                       ["上一行的結尾", "早晨精神飽滿，我們更要把握這段時光"])

    assert lettering(result) == ["上一行的結尾", "❶早晨精神飽滿，我們更要把握這段時光"]


def test_the_first_character_of_a_line_is_corrected_when_the_others_start_their_line_there():
    result = reconcile(draft(["產品特色", "幫助維持日常作息"]), "產品特色\n輔助維持日常作息", ["產品特色", "輔助維持日常作息"])

    assert lettering(result) == ["產品特色", "輔助維持日常作息"]


def test_the_first_character_stays_when_the_others_only_ran_on_from_another_line():
    """「參加」 was nearly replaced by the end of the line above, 「空轉轉」."""
    result = reconcile(draft(["參加活動，抽出今天的幸運兒"]), "一起來晴空轉轉\n活動，抽出今天的幸運兒",
                       ["一起來晴空轉轉", "活動，抽出今天的幸運兒"])

    assert lettering(result)[0] == "參加活動，抽出今天的幸運兒"
    assert result["corrections"] == []


def test_a_difference_one_character_from_the_start_of_a_line_is_left():
    """One shared character does not show the drafted line is the print the others read there."""
    drafted = "好參加活動，抽出今天的幸運兒"
    result = reconcile(draft([drafted]), "一起來晴空轉轉好\n玩耍活動，抽出今天的幸運兒",
                       ["一起來晴空轉轉好", "玩耍活動，抽出今天的幸運兒"])

    assert lettering(result)[0] == drafted
    assert result["corrections"] == []


def test_two_shared_characters_each_side_do_not_join_unrelated_sentences():
    drafted = "想和我一起去看海邊日出，三天就出發"
    result = reconcile(draft([drafted]), "想和海邊做朋友嗎？\n祕訣就是早起", ["想和海邊做朋友嗎？", "祕訣就是早起"])

    assert lettering(result)[0] == drafted
    assert result["corrections"] == []


def test_the_last_word_stays_when_the_others_end_their_line_before_it():
    drafted = "活動辦法請見官網公告"
    result = reconcile(draft([drafted]), "活動辦法請見官網\n首頁還有更多優惠", ["活動辦法請見官網", "首頁還有更多優惠"])

    assert lettering(result)[0] == drafted
    assert result["corrections"] == []


def test_the_end_of_a_line_is_corrected_when_the_others_read_as_much_of_the_line_with_it():
    result = reconcile(draft(["#走了一圈宇宙"]), "#走了一趟雲端", ["#走了一趟雲端"])

    assert lettering(result) == ["#走了一趟雲端"]


@pytest.mark.parametrize("drafted, read", [("新春限定特賣", "年終回饋特賣"), ("特賣新春限定", "特賣年終回饋")])
def test_a_line_that_shares_only_one_end_with_the_others_is_not_rewritten(drafted, read):
    result = reconcile(draft([drafted]), read, [read])

    assert lettering(result) == [drafted, read]


def test_three_characters_are_too_few_to_tell_a_misreading():
    result = reconcile(draft(["幫助您"]), "輔助您", ["輔助您"])

    assert lettering(result)[0] == "幫助您"
    assert result["corrections"] == []


def test_a_short_line_both_others_read_whole_is_corrected():
    result = reconcile(draft(["年終太促銷"]), "年終大促銷", ["年終大促銷"])

    assert lettering(result) == ["年終大促銷"]


def test_print_ocr_wrapped_onto_lines_that_are_not_neighbours_is_read():
    """PaddleOCR lists phone screens standing side by side row by row."""
    result = reconcile(draft(["一起蒐集園區的戮章，有機會獲得野餐墊"]), "一起蒐集園區的戳章，有機會獲得野餐墊",
                       ["一起蒐集園區的戳", "右邊畫面的標題", "章，有機會獲得野餐墊", "右邊畫面的內文"])

    assert lettering(result) == ["一起蒐集園區的戳章，有機會獲得野餐墊"]


def test_a_link_changes_into_the_one_ocr_reads_whole():
    result = reconcile(draft(["立即入手 https://example.test/k7mqT"]), "立即入手 https://example.test/k7mgT",
                       ["立即入手https://example.test/k7mgT"])

    assert lettering(result) == ["立即入手 https://example.test/k7mgT"]


def test_a_link_ocr_cut_short_is_not_changed():
    result = reconcile(draft(["立即入手 https://example.test/k7mqT"]), "立即入手 https://example.test/k7mgT",
                       ["立即入手https://example.test/k7mg"])

    assert lettering(result) == ["立即入手 https://example.test/k7mqT"]


@pytest.mark.parametrize("ocr", ["滿意度 14.36", "滿意度 4.365"])
def test_a_number_changes_only_into_one_ocr_reads_whole(ocr):
    result = reconcile(draft(["滿意度 4.26"]), "滿意度 4.36", [ocr])

    assert lettering(result) == ["滿意度 4.26"]


def test_a_number_both_others_read_whole_is_written_in():
    assert lettering(reconcile(draft(["滿意度 4.26"]), "滿意度 4.36", ["滿意度 4.36"])) == ["滿意度 4.36"]


def test_a_number_is_not_changed_when_the_picture_prints_the_drafted_one_too():
    """The drafted line may be another line with its label misread: its number is on the picture."""
    result = reconcile(draft(["特價 690 元"]), "特價 590 元", ["特價 590 元", "定價 690 元"])

    assert lettering(result)[0] == "特價 690 元"
    assert result["corrections"] == []


def test_a_digit_the_draft_left_out_goes_before_the_number_it_belongs_to():
    result = reconcile(draft(["定價 $3,888"]), "定價 $13,888", ["定價 $13,888"])

    assert lettering(result) == ["定價 $13,888"]


def test_a_number_is_not_lengthened_when_the_picture_prints_the_drafted_one_too():
    result = reconcile(draft(["定價 $3,888"]), "定價 $13,888", ["定價 $13,888", "優惠價 $3,888"])

    assert lettering(result)[0] == "定價 $3,888"
    assert result["corrections"] == []


def test_a_line_the_second_reading_missed_is_not_turned_into_its_neighbour():
    """The second reading has one of two lines that differ in a word; OCR read both, one with a slip elsewhere."""
    result = reconcile(draft(["本週日場次已額滿，請改選其他時段"]), "本週六場次已額滿，請改選其他時段",
                       ["本週六場次已額滿，請改選其他時段", "本週日場次已額滿，請改迭其他時段"])

    assert lettering(result) == ["本週日場次已額滿，請改選其他時段", "本週六場次已額滿，請改選其他時段"]
    assert [k["why"] for k in result["kept"]] == ["the picture also prints the drafted wording"]


def test_a_price_the_picture_also_prints_is_not_changed_into_its_neighbour():
    """Both other readers missed one of two prices; the draft's line is not a misreading of the other."""
    result = reconcile(draft(["野餐墊 定價$590", "保溫瓶 定價$690"]), "野餐墊 定價$590\n保溫瓶",
                       ["野餐墊 定價$590", "保溫瓶 定價$690"])

    assert lettering(result) == ["野餐墊 定價$590", "保溫瓶 定價$690"]


def test_a_line_is_not_turned_into_a_second_copy_of_another_line():
    result = reconcile(draft(["方案A 每月$5,999", "方案B 每月$6,999"]), "方案A 每月$5,999", ["方案A 每月$5,999"])

    assert lettering(result) == ["方案A 每月$5,999", "方案B 每月$6,999"]


def test_wording_the_document_itself_writes_is_kept():
    """Both other readers took a crowdfunding site's 「嘖嘖」 for 「噴噴」; the report's own text names it."""
    result = reconcile(draft(["本專案於嘖嘖平台上線"]), "本專案於噴噴平台上線", ["本專案於噴噴平台上線"],
                       document_text="募資通路選擇嘖嘖，預計六月上線。")

    assert lettering(result) == ["本專案於嘖嘖平台上線"]
    assert [k["why"] for k in result["kept"]] == ["the document writes the drafted wording"]


def test_the_documents_wording_is_kept_when_the_misread_character_is_the_last_but_one_of_its_line():
    """There the difference takes in the unchanged last character; it stands in the same place on both sides."""
    result = reconcile(draft(["本月主廚 林曉嵐師", "週年慶全館八折"]), "本月主廚 林曉風師\n週年慶全館八折",
                       ["本月主廚 林曉風師", "週年慶全館八折"], document_text="甜點由主廚林曉嵐師傅監製。")

    assert lettering(result) == ["本月主廚 林曉嵐師", "週年慶全館八折"]
    assert [k["why"] for k in result["kept"]] == ["the document writes the drafted wording"]


def test_characters_the_others_read_in_another_order_were_not_misread_alike():
    """Two readers misread a character the same way only where it stands: 「針對」 against 「對付」 is
    other wording, though the document writes 「針對」 elsewhere as any document does."""
    result = reconcile(draft(["晴諾米，針對乾燥肌膚"]), "晴諾米，對付乾燥肌膚", ["晴諾米，對付乾燥肌膚"],
                       document_text="本計畫針對會員經營提出三項策略。")

    assert lettering(result) == ["晴諾米，對付乾燥肌膚"]


def test_the_document_does_not_decide_between_two_wordings_it_writes_both():
    result = reconcile(draft(["佔整體業績三成"]), "占整體業績三成", ["占整體業績三成"],
                       document_text="門市佔整體營收兩成。\n網購占整體營收八成。")

    assert lettering(result) == ["占整體業績三成"]


def test_a_name_the_document_writes_is_kept_though_one_character_differs():
    result = reconcile(draft(["晴諾米創辦人林曉嵐致詞"]), "晴諾米創辦人林曉風致詞", ["晴諾米創辦人林曉風致詞"],
                       document_text="本次活動由創辦人林曉嵐致詞開場。")

    assert lettering(result) == ["晴諾米創辦人林曉嵐致詞"]


def test_a_line_only_the_other_two_read_is_added_to_the_lettering():
    result = reconcile(draft(["晴諾米守護你"]), "晴諾米守護你\n#走了一趟雲端", ["晴諾米守護你", "#走了一趟雲端"])

    assert lettering(result) == ["晴諾米守護你", "#走了一趟雲端"]
    assert result["added"] == ["#走了一趟雲端"]


def test_print_the_draft_broke_into_two_lines_is_not_added_again():
    result = reconcile(draft(["邀請你成為晴諾米", "官方帳號好友"]), "邀請你成為晴諾米官方帳號好友", ["邀請你成為晴諾米官方帳號好友"])

    assert lettering(result) == ["邀請你成為晴諾米", "官方帳號好友"]
    assert result["added"] == []


def test_a_short_line_is_added_when_ocr_reads_it_as_a_line_of_its_own():
    result = reconcile(draft(["晴諾米守護你"]), "晴諾米守護你\n熱銷\n新品", ["晴諾米守護你", "熱銷", "全新品牌"])

    assert result["added"] == ["熱銷"]


def test_a_line_the_second_reading_repeats_is_added_once():
    result = reconcile(draft(["晴諾米守護你"]), "晴諾米守護你\n#走了一趟雲端\n#走了一趟雲端",
                       ["晴諾米守護你", "#走了一趟雲端"])

    assert result["added"] == ["#走了一趟雲端"]


def test_a_line_only_the_second_reading_has_is_not_added():
    result = reconcile(draft(["晴諾米守護你"]), "晴諾米守護你\n#走了一趟雲端", ["晴諾米守護你"])

    assert lettering(result) == ["晴諾米守護你"]
    assert result["added"] == []


def test_ocr_writing_simplified_glyphs_is_not_a_difference():
    result = reconcile(draft(["領取晴諾米體驗組"]), "領取晴諾米體驗組", ["领取晴诺米体验组"])

    assert lettering(result) == ["領取晴諾米體驗組"]
    assert result["corrections"] == []


def test_a_correction_is_written_in_the_script_of_the_draft():
    result = reconcile(draft(["立即領取體驗包"]), "立即领取体验组", ["立即领取体验组"])

    assert lettering(result) == ["立即領取體驗組"]


def test_a_lookalike_letter_of_another_script_is_the_same_print():
    result = reconcile(draft(["晴諾茶葉ㄚ倫的訊息"]), "晴諾茶葉Y倫的訊息", ["晴諾茶葉Y倫的訊息"])

    assert lettering(result) == ["晴諾茶葉ㄚ倫的訊息"]


def test_a_corrected_draft_needs_no_further_correction():
    readings = "雲朵水餃哪裡買？\n#走了一趟雲端", ["雲朵水餃哪裡買？", "#走了一趟雲端"]
    once = reconcile(draft(["雲朵水餉哪裡買？"], keywords=["水餉"]), *readings)

    again = reconcile(once["output"], *readings)

    assert again["output"] == once["output"]
    assert again["corrections"] == [] and again["added"] == []


def test_a_short_keyword_cut_from_a_misread_line_is_corrected_with_it():
    result = reconcile(draft(["晴空茶坊 桂花鳥龍"], keywords=["桂花鳥龍", "晴空茶坊"]), "晴空茶坊 桂花烏龍", ["晴空茶坊桂花烏龍"])

    assert lettering(result) == ["晴空茶坊 桂花烏龍"]
    assert result["output"]["keywords"] == ["桂花烏龍", "晴空茶坊"]


def test_description_wording_about_the_picture_is_not_bent_to_its_print():
    described = "畫面左側是一個坐在樹枝上的孩子，右側為晴諾米產品盒。"
    result = reconcile(draft(["每棵老樹的樹枝裡，都住著小精靈"], structured=described),
                       "每棵老樹的樹幹裡，都住著小精靈", ["每棵老樹的樹幹裡，都住著小精靈"])

    assert lettering(result) == ["每棵老樹的樹幹裡，都住著小精靈"]
    assert result["output"]["structured_content"] == described


def test_a_sentence_about_the_picture_keeps_its_own_words():
    """A fact 「Q3 主題為…」 lost 「主題為」 and a caption's 「展示」 became 「出現」: the picture prints the
    title without the one and the step with the other, and both sentences were the draft's own."""
    fact, caption = "Q3 主題為生活習慣（早晨篇），共四個選項。", "步驟三，展示抽獎結果頁共 8 種"
    result = reconcile(draft(["Q3 生活習慣（早晨篇）", "雲朵水餉哪裡買？"], facts=[fact], caption=caption),
                       "Q3 生活習慣（早晨篇）\n雲朵水餃哪裡買？\n步驟三 出現抽獎結果頁共 8 種",
                       ["Q3 生活習慣（早晨篇）", "雲朵水餃哪裡買？", "步驟三 出現抽獎結果頁共 8 種"])

    assert result["output"]["facts"] == [fact]
    assert result["output"]["semantic_caption"] == caption
    assert [c["field"] for c in result["corrections"]] == ["all_text"]


def test_a_sentence_about_the_picture_is_not_given_lettering_it_left_out():
    fact = "「同事推薦」48 則居首位。"
    result = reconcile(draft(["同事推薦 48", "自己選購 27", "店員介紹 9 則"], facts=[fact]),
                       "同事推薦 48 則\n自己選購 27\n店員介紹 9 則回應",
                       ["同事推薦 48 則", "自己選購 27", "店員介紹 9 則回應"])

    assert result["output"]["facts"] == [fact]


def test_a_phrase_cut_from_a_misread_line_is_corrected_with_it():
    result = reconcile(draft(["雲朵水餉哪裡買？"], keywords=["水餉哪裡買", "雲朵"]), "雲朵水餃哪裡買？", ["雲朵水餃哪裡買？"])

    assert result["output"]["keywords"] == ["水餃哪裡買", "雲朵"]


def test_a_piece_that_ends_where_a_word_was_left_out_does_not_take_the_word():
    result = reconcile(draft(["門巿年成長率82%"], keywords=["巿年成長率"]), "門市年成長率約82%", ["門市年成長率約82%"])

    assert lettering(result)[0] == "門巿年成長率約82%"
    assert result["output"]["keywords"] == ["巿年成長率"]


def test_a_keyword_the_picture_prints_as_drafted_stays():
    result = reconcile(draft(["雲朵水餉哪裡買？", "水餉屋"], keywords=["水餉"]), "雲朵水餃哪裡買？\n水餉屋",
                       ["雲朵水餃哪裡買？", "水餉屋"])

    assert lettering(result) == ["雲朵水餃哪裡買？", "水餉屋"]
    assert result["output"]["keywords"] == ["水餉"]


def test_a_misreading_drafted_twice_is_corrected_once_where_a_description_repeats_it():
    result = reconcile(draft(["門市年成長率82%", "門市年成長率82%"], facts=["門市年成長率82%，為歷年最高。"]),
                       "門市年成長率約82%\n門市年成長率約82%", ["門市年成長率約82%", "門市年成長率約82%"])

    assert result["output"]["facts"] == ["門市年成長率約82%，為歷年最高。"]


def test_a_word_of_a_description_that_only_resembles_a_misreading_stays():
    """「即刻天場」 is corrected to 「即刻入場」; 「今天場地」 in the description is not that misreading."""
    result = reconcile(draft(["限量開賣，即刻天場"], caption="今天場地開放的限量通知"), "限量開賣，即刻入場", ["限量開賣，即刻入場"])

    assert lettering(result) == ["限量開賣，即刻入場"]
    assert result["output"]["semantic_caption"] == "今天場地開放的限量通知"


def test_every_change_is_recorded_with_what_each_reader_read():
    result = reconcile(draft(["雲朵水餉哪裡買？"]), "雲朵水餃哪裡買？", ["雲朵水餃", "哪裡買？"])

    assert result["corrections"] == [{"field": "all_text", "drafted_line": "雲朵水餉哪裡買？",
                                      "corrected_line": "雲朵水餃哪裡買？", "drafted": "餉", "read": "餃",
                                      "second_reading": "雲朵水餃哪裡買？", "ocr": "雲朵水餃\n哪裡買？"}]


def lost_wording(before, after, size=4):
    """Stretches of the old text's lines the new text has in no line (the user's check for lost information, 2026-07)."""
    def grams(output):
        lines = "\n".join([output["semantic_caption"], output["structured_content"], *output["all_text"],
                           *output["facts"], *output["keywords"]]).split("\n")
        letters = ["".join(ch for ch in line if ch.isalnum()) for line in lines]
        return {line[i:i + size] for line in letters for i in range(max(1, len(line) - size + 1)) if line}
    return sorted(grams(before) - grams(after))


def test_nothing_is_lost_but_the_wording_a_recorded_correction_replaced():
    before = draft(["雲朵水餉哪裡買？", "門市年成長率82%", "晴諾米守護你", "趁早預約幫助長輩打好基礎！"],
                   structured="- 標題：雲朵水餉哪裡買？\n- 門市年成長率82%", keywords=["水餉"])
    result = reconcile(before, "雲朵水餃哪裡買？\n門市年成長率約82%\n趁早預約幫長輩打好基礎！\n#走了一趟雲端",
                       ["雲朵水餃哪裡買？", "門市年成長率約82%", "趁早預約幫長輩打好基礎！", "#走了一趟雲端"])

    replaced = [c["drafted_line"] for c in result["corrections"]]
    assert all(any(gram in "".join(ch for ch in line if ch.isalnum()) for line in replaced)
               for gram in lost_wording(before, result["output"]))
    assert "晴諾米守護你" in lettering(result)


def test_without_other_readings_nothing_changes():
    given = draft(["雲朵水餉哪裡買？"], structured="標題與產品盒")

    assert reconcile(given, "", [])["output"] == given
    assert reconcile(given, "", ["雲朵水餃哪裡買？"])["output"] == given


# What is left after the corrections: each delivered line is judged by whether another reader reads it.
# Run of 2026-12-23: of about 1,530 delivered lines 84 % were read alike by a second reader and
# 7 % otherwise, yet one such line held its whole picture: 37 of 62.

def judged(lines, reading, ocr, **options):
    return judge_lettering(lines, reading, ocr, **options)


def test_a_line_another_reader_reads_alike_is_backed():
    verdict = judged(["晴空茶坊 桂花烏龍", "週年慶全館八折"], "晴空茶坊 桂花烏龍", ["週年慶全館八折"])

    assert verdict["backed"] == ["晴空茶坊 桂花烏龍", "週年慶全館八折"]
    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "lettering_match")


def test_a_line_read_alike_by_one_and_otherwise_by_the_other_is_backed():
    verdict = judged(["晴空茶買一送一優惠"], "晴空茶買一送一優惠", ["晴空荼買一送一優惠"])

    assert verdict["status"] == "confirmed" and not verdict["disputed"]


def test_a_line_nobody_reads_alike_and_one_reads_otherwise_is_disputed_with_both_readings():
    verdict = judged(["週年慶全館八折", "雲朵水餉買二送一"], "週年慶全館八折", ["週年慶全館八折", "雲朵水餃買三送一"])

    assert verdict["status"] == "disputed"
    assert verdict["disputed"] == [{"delivered_line": "雲朵水餉買二送一", "second_reading": "", "ocr": "雲朵水餃買三送一"}]


def test_the_second_reading_disputing_a_line_is_quoted_as_it_wrote_it():
    verdict = judged(["滿意度 4.26 分"], "滿意度 4.36 分", [])

    assert verdict["disputed"] == [{"delivered_line": "滿意度 4.26 分", "second_reading": "滿意度 4.36 分", "ocr": ""}]


def test_ocr_stopping_short_of_a_line_disputes_nothing():
    verdict = judged(["週年慶全館八折", "會員獨享價", "GRAND OPENING"], "週年慶全館八折", ["週年慶全館八折", "會員獨享", "OPENING"])

    assert verdict["status"] == "confirmed" and verdict["alone"] == ["會員獨享價", "GRAND OPENING"]
    assert verdict["evidence"] == "lettering_partial"


def test_ocr_mistaking_a_digit_or_a_latin_letter_disputes_nothing():
    verdict = judged(["週年慶全館八折", "門市01號店", "TEA88 Capsule"], "週年慶全館八折",
                     ["週年慶全館八折", "門市o1號店", "TEA88 Capsulo"])

    assert verdict["status"] == "confirmed" and not verdict["disputed"]


def test_the_second_reading_differing_in_a_digit_does_dispute():
    verdict = judged(["定價 3,888 元"], "定價 3,688 元", ["定價"])

    assert verdict["status"] == "disputed"


def test_a_line_no_other_reader_has_anything_like_stands_alone():
    verdict = judged(["週年慶全館八折", "本活動主辦單位保留修改權利"], "週年慶全館八折", ["週年慶全館八折"])

    assert verdict["alone"] == ["本活動主辦單位保留修改權利"]
    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "lettering_partial")


def test_a_line_the_draft_marked_unread_is_neither_backed_nor_disputed():
    verdict = judged(["週年慶全館八折", "憑券再折[?]元"], "週年慶全館八折\n憑券再折50元", ["週年慶全館八折"])

    assert verdict["unread"] == ["憑券再折[?]元"] and verdict["status"] == "confirmed"


def test_lettering_of_which_no_line_is_read_alike_is_unread():
    verdict = judged(["週年慶全館八折", "憑券再折五十元"], "", ["晴空"])

    assert (verdict["status"], verdict["evidence"]) == ("unread", None)


# A picture delivering no lettering had "nothing to judge", and its whole page went to a model audit
# for it (2026-12-24: a 58 x 52 emblem in a table cell, of which PaddleOCR made 「ミ」). Whether a
# picture has lettering is something its readers can say.

def test_a_picture_delivering_no_lettering_is_confirmed_when_the_second_reading_found_none_either():
    verdict = judged([], "A round emblem with three slanted strokes.", ["ミ"], found_none=True)

    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "no_lettering")


def test_ocr_reading_nothing_confirms_a_picture_delivering_no_lettering():
    verdict = judged([], "", [])

    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "no_lettering")


def test_a_picture_delivering_no_lettering_that_no_other_reader_looked_at_is_not_confirmed():
    verdict = judged([], "", None)

    assert (verdict["status"], verdict["evidence"]) == ("unread", None)


def test_lettering_ocr_reads_on_a_picture_delivering_none_is_reported():
    verdict = judged([], "A storefront photo.", ["晴空茶坊", "川"], found_none=True)

    assert verdict["status"] == "missed" and verdict["missed"] == ["晴空茶坊"]


def test_lettering_the_second_reading_reads_on_a_picture_delivering_none_is_reported():
    verdict = judged([], "晴空茶坊\n週年慶全館八折", [])

    assert verdict["status"] == "missed" and verdict["missed"] == ["晴空茶坊", "週年慶全館八折"]


def test_lettering_another_reader_saw_and_could_not_read_is_reported_too():
    assert judged([], "[?]", [])["missed"] == ["[?]"]


def test_the_drafting_models_own_second_reading_finding_none_confirms_nothing():
    assert judged([], "A round emblem.", None, found_none=True, independent=False)["status"] == "unread"
    assert judged([], "A round emblem.", [], found_none=True, independent=False)["status"] == "confirmed"


def test_what_a_second_reading_that_found_no_lettering_wrote_is_no_reading_of_a_line():
    # Its text then describes the picture; without the flag this line would stand disputed.
    assert judged(["週年慶全館八折"], "週年慶全館七折", [])["status"] == "disputed"
    assert judged(["週年慶全館八折"], "週年慶全館七折", [], found_none=True)["status"] == "unread"


# A picture Word keeps as a drawing is printed by its page as text. One chart's 92 delivered lines
# stood word for word in the page's text layer (2026-12-24), and no reader had been given the chart:
# the file holds it as a metafile no picture library opens.

def test_a_line_the_page_prints_as_text_is_backed_by_the_print():
    verdict = judged(["入會年度", "續訂人數"], "", None, printed=["入會年度", "續訂人數", "單位：人"])

    assert verdict["backed"] == ["入會年度", "續訂人數"]
    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "lettering_printed")


def test_lettering_backed_partly_by_the_print_and_partly_by_a_reader_is_a_match():
    verdict = judged(["入會年度", "晴空茶坊"], "", ["晴空茶坊"], printed=["入會年度"])

    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "lettering_match")


def test_a_line_only_the_draft_has_beside_printed_ones_leaves_the_lettering_partly_checked():
    verdict = judged(["入會年度", "本圖僅供參考"], "", None, printed=["入會年度"])

    assert (verdict["status"], verdict["evidence"]) == ("confirmed", "lettering_partial")


def test_a_line_the_page_prints_otherwise_is_disputed_with_the_printed_wording():
    verdict = judged(["入會年分人數統計"], "", None, printed=["入會年份人數統計"])

    assert verdict["status"] == "disputed"
    assert verdict["disputed"] == [{"delivered_line": "入會年分人數統計", "second_reading": "", "ocr": "",
                                    "printed": "入會年份人數統計"}]


def test_a_picture_the_page_does_not_print_is_judged_as_before():
    verdict = judged(["週年慶全館八折", "雲朵水餉買二送一"], "週年慶全館八折", ["雲朵水餃買三送一"])

    assert verdict["disputed"] == [{"delivered_line": "雲朵水餉買二送一", "second_reading": "", "ocr": "雲朵水餃買三送一"}]


def test_a_short_line_counts_only_as_a_line_of_its_own():
    verdict = judged(["八折"], "週年慶全館八折起", ["週年慶全館八折起"])

    assert verdict["backed"] == [] and verdict["status"] == "unread"
    assert judged(["八折"], "八折", [])["status"] == "confirmed"


def test_a_line_wrapped_over_two_printed_lines_is_backed():
    verdict = judged(["消費滿千元即贈晴空茶包一盒數量有限"], "", ["消費滿千元即贈晴空茶包一盒", "數量有限"])

    assert verdict["status"] == "confirmed"


def test_the_drafting_models_own_second_reading_backs_nothing():
    lines = ["週年慶全館八折"]

    assert judged(lines, "週年慶全館八折", [], independent=False)["status"] == "unread"
    assert judged(lines, "週年慶全館八折", ["週年慶全館八折"], independent=False)["status"] == "confirmed"


def test_several_lines_in_one_entry_are_judged_line_by_line():
    verdict = judged(["晴空茶坊 桂花烏龍\n雲朵水餉買二送一"], "晴空茶坊 桂花烏龍", ["雲朵水餃買三送一"])

    assert verdict["backed"] == ["晴空茶坊 桂花烏龍"] and len(verdict["disputed"]) == 1


def test_simplified_glyphs_of_ocr_dispute_nothing():
    verdict = judged(["歡迎蒞臨參觀選購"], "", ["欢迎莅临参观选购"])

    assert verdict["status"] == "confirmed"


def test_ocr_taking_a_letter_for_a_simple_character_disputes_nothing():
    verdict = judged(["週年慶全館八折", "TOP 10 排行榜"], "週年慶全館八折", ["週年慶全館八折", "丁OP 10 排行榜"])

    assert verdict["status"] == "confirmed" and verdict["alone"] == ["TOP 10 排行榜"]


def test_a_character_one_reader_has_inside_the_line_and_the_draft_lacks_is_disputed():
    verdict = judged(["新鮮現泡不加糖"], "", ["新鮮現泡絕不加糖"])

    assert verdict["status"] == "disputed"


def test_a_line_unlike_any_other_readers_line_is_not_compared_with_one():
    verdict = judged(["週年慶全館八折", "憑券再折五十元"], "週年慶全館八折", ["週年慶全館八折", "憑發票兌換贈品"])

    assert verdict["alone"] == ["憑券再折五十元"] and not verdict["disputed"]


# A logo's first stroke was drafted as a digit before the brand name in each of three pictures of one
# report (2026-12-23). Both other readers read the name alone, and the report's own text writes it
# so on every page; nothing compared them, for a mark at a line's end has nothing opposite it.

BRAND_PAGE = "晴空坊成立於二〇一九年\n晴空坊的門市設於河岸"


def test_a_mark_before_a_line_goes_when_both_read_the_line_without_it_and_the_document_writes_it_so():
    result = reconcile(draft(["1晴空坊", "Tea.House"]), "晴空坊\nTea.House", ["晴空坊", "Tea.House"],
                       document_text=BRAND_PAGE)

    assert lettering(result) == ["晴空坊", "Tea.House"]
    assert [(c["drafted"], c["read"], c["corrected_line"]) for c in result["corrections"]] == [("1", "", "晴空坊")]
    assert judge_lettering(lettering(result), "晴空坊\nTea.House", ["晴空坊", "Tea.House"])["evidence"] == "lettering_match"


def test_a_mark_after_a_line_goes_the_same_way():
    result = reconcile(draft(["晴空坊7"]), "晴空坊", ["晴空坊"], document_text=BRAND_PAGE)

    assert lettering(result) == ["晴空坊"]


def test_the_mark_is_taken_out_of_the_description_that_repeats_it():
    result = reconcile(draft(["1晴空坊"], caption="標誌上方為「1晴空坊」，下方為英文", keywords=["1晴空坊", "標誌"]),
                       "晴空坊", ["晴空坊"], document_text=BRAND_PAGE)

    assert result["output"]["semantic_caption"] == "標誌上方為「晴空坊」，下方為英文"
    assert result["output"]["keywords"] == ["晴空坊", "標誌"]


def test_a_mark_stays_when_the_document_does_not_write_the_line_without_it():
    result = reconcile(draft(["1晴空坊"]), "晴空坊", ["晴空坊"], document_text="本店每週二公休")

    assert lettering(result) == ["1晴空坊"]
    assert result["corrections"] == []


def test_a_mark_stays_when_the_document_writes_the_line_with_it():
    result = reconcile(draft(["1晴空坊"]), "晴空坊", ["晴空坊"], document_text=BRAND_PAGE + "\n1晴空坊旗艦店")

    assert lettering(result) == ["1晴空坊"]


def test_a_mark_stays_when_only_one_reader_reads_the_line_without_it():
    assert lettering(reconcile(draft(["1晴空坊"]), "1晴空坊", ["晴空坊"], document_text=BRAND_PAGE)) == ["1晴空坊"]
    assert lettering(reconcile(draft(["1晴空坊"]), "晴空坊", ["1晴空坊"], document_text=BRAND_PAGE)) == ["1晴空坊"]


def test_a_mark_stays_when_a_reader_reads_it_on_a_line_of_its_own():
    assert lettering(reconcile(draft(["1晴空坊"]), "1\n晴空坊", ["晴空坊"], document_text=BRAND_PAGE)) == ["1晴空坊"]
    assert lettering(reconcile(draft(["1晴空坊"]), "晴空坊", ["1", "晴空坊"], document_text=BRAND_PAGE)) == ["1晴空坊"]


def test_a_spot_the_draft_could_not_read_before_a_line_keeps_its_mark():
    result = reconcile(draft(["[?]晴空坊"]), "晴空坊", ["晴空坊"], document_text=BRAND_PAGE)

    assert lettering(result) == ["[?]晴空坊"]


def test_a_line_no_longer_than_a_mark_is_left_whole():
    result = reconcile(draft(["1晴空"]), "晴空", ["晴空"], document_text="晴空萬里的午後")

    assert lettering(result) == ["1晴空"]


def test_a_mark_stays_when_the_others_read_the_rest_only_inside_a_longer_line():
    result = reconcile(draft(["1晴空坊"]), "歡迎光臨晴空坊河岸店", ["歡迎光臨晴空坊河岸店"], document_text=BRAND_PAGE)

    assert lettering(result)[0] == "1晴空坊"
    assert result["corrections"] == []


def test_a_mark_stays_when_one_reader_has_the_rest_only_inside_a_longer_line():
    longer = "歡迎光臨晴空坊河岸店"
    kept = reconcile(draft(["1晴空坊"]), longer, ["晴空坊"], document_text=BRAND_PAGE)
    assert lettering(kept)[0] == "1晴空坊" and kept["corrections"] == []
    kept = reconcile(draft(["1晴空坊"]), "晴空坊", [longer], document_text=BRAND_PAGE)
    assert lettering(kept)[0] == "1晴空坊" and kept["corrections"] == []


def test_more_than_a_mark_is_not_taken_off_a_line():
    result = reconcile(draft(["新開幕晴空坊"]), "晴空坊", ["晴空坊"], document_text=BRAND_PAGE)

    assert lettering(result) == ["新開幕晴空坊"]


def test_a_line_is_not_cut_down_to_one_the_draft_already_has():
    result = reconcile(draft(["1晴空坊", "晴空坊"]), "晴空坊", ["晴空坊"], document_text=BRAND_PAGE)

    assert lettering(result) == ["1晴空坊", "晴空坊"]
