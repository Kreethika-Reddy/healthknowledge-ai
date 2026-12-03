"""Unit tests for deterministic helpers in src/rag/pipeline.py."""
from types import SimpleNamespace

from src.rag.pipeline import (
    covers_question,
    dedupe_sentences,
    drop_misattributed,
    fix_tokens,
    normalize_citations,
    urgent_line,
)


def make_hit(title: str, url: str, text: str):
    return SimpleNamespace(title=title, url=url, text=text, score=0.85)


def test_normalize_citations():
    assert normalize_citations("Anemia reduces oxygen. [1] Next sentence.") == (
        "Anemia reduces oxygen [1]. Next sentence."
    )
    assert normalize_citations("Done [1]. [1][2]") == "Done [1]."


def test_dedupe_sentences_catches_near_duplicates():
    text = (
        "Foot problems happen from nerve damage and blood flow [1]. "
        "Foot problems develop from nerve damage and reduced blood flow [1]. "
        "Eye disease can cause vision loss [2]."
    )
    cleaned, dropped = dedupe_sentences(text)
    assert len(dropped) == 1
    assert "Eye disease" in cleaned


def test_fix_tokens_repairs_acronym_and_drops_ungrounded_numbers():
    hits = [make_hit("Stroke", "https://medlineplus.gov/stroke.html", "Use the F.A.S.T. test. Call 911 right away.")]
    text = "Use the F.A.T.S. test [1]. Wait 45 minutes before acting [1]."
    fixed, repaired, dropped = fix_tokens(text, hits)
    assert repaired == {"F.A.T.S.": "F.A.S.T."}
    assert "F.A.S.T." in fixed
    assert len(dropped) == 1
    assert "45" not in fixed


def test_urgent_line_list_aware_for_stroke_and_overdose():
    stroke_hit = make_hit(
        "Stroke",
        "https://medlineplus.gov/stroke.html",
        'Think "FAST" and look for:\n- Face drooping\n- Arm weakness\n- Speech difficulty\n- Time to call 911',
    )
    sources = [{"n": 1, "url": "https://medlineplus.gov/stroke.html", "cited": True}]
    line, n = urgent_line([stroke_hit], sources)
    assert n == 1
    assert line == 'Think "FAST" and look for: Face drooping; Arm weakness; Speech difficulty; Time to call 911.'

    od_hit = make_hit(
        "Opioid Overdose",
        "https://medlineplus.gov/opioidoverdose.html",
        "If you think someone is having an opioid overdose:\n- Call 911 immediately\n- Give the person naloxone, if it is available.",
    )
    od_sources = [{"n": 1, "url": "https://medlineplus.gov/opioidoverdose.html", "cited": True}]
    od_line, _ = urgent_line([od_hit], od_sources)
    assert od_line == (
        "If you think someone is having an opioid overdose: "
        "Call 911 immediately; Give the person naloxone, if it is available."
    )


def test_drop_misattributed_recites_true_fact_and_drops_blend():
    hits = [
        make_hit("Diabetes Complications", "https://medlineplus.gov/dc.html", "Foot problems happen from nerve damage and reduced blood flow to feet."),
        make_hit("Diabetic Eye Problems", "https://medlineplus.gov/eye.html", "Diabetic retinopathy can damage blood vessels in the retina and cause blindness."),
    ]
    sources = [
        {"n": 1, "url": "https://medlineplus.gov/dc.html", "cited": True},
        {"n": 2, "url": "https://medlineplus.gov/eye.html", "cited": True},
    ]
    text = (
        "Diabetic retinopathy damages retina blood vessels [2]. "
        "Foot problems happen from nerve damage and reduced blood flow [2]. "
        "Retinopathy and retina blindness with foot problems [1]."
    )
    new_text, dropped, recited = drop_misattributed(text, hits, sources)
    assert len(recited) == 1
    assert "Foot problems happen from nerve damage and reduced blood flow [1]." in new_text
    assert len(dropped) == 1


def test_covers_question_blocks_off_topic():
    hits = [make_hit("Inhalants", "https://medlineplus.gov/inhalants.html", "Inhalants can cause liver damage.")]
    assert covers_question("What is paracetamol used for?", hits) is False
    assert covers_question("What damage do inhalants cause?", hits) is True