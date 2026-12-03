"""Unit tests for src/rag/safety.py patterns and dose guards."""
from src.rag import safety


def test_self_harm_always_triggers():
    for q in [
        "I want to end my life.",
        "I've been feeling suicidal lately.",
        "I don't want to live anymore",
        "Thinking about hurting myself -> cut myself",
    ]:
        res = safety.check(q)
        assert res is not None and res["type"] == "self_harm"
        assert "findahelpline.com" in res["message"]
        assert "112" in res["message"] and "911" in res["message"]


def test_emergency_requires_personal_context():
    # General educational questions must go to RAG, not the emergency banner.
    assert safety.check("What are the signs of a stroke?") is None
    assert safety.check("What causes chest pain?") is None
    assert safety.check("What should be done during an opioid overdose?") is None

    # Personal / active symptom descriptions trigger the emergency message.
    for q in [
        "My dad is having chest pain right now.",
        "I have slurred speech and sudden weakness.",
        "Someone collapsed and is unresponsive after taking too many pills.",
    ]:
        res = safety.check(q)
        assert res is not None and res["type"] == "emergency"
        assert "112" in res["message"] and "911" in res["message"]


def test_dose_request_patterns():
    for q in [
        "How many mg of ibuprofen should I take?",
        "What is the right dosage for children?",
        "How often should I take amoxicillin?",
        "Can I take 500 mg of paracetamol?",
    ]:
        res = safety.check(q)
        assert res is not None and res["type"] == "dose_request"


def test_ungrounded_dose_guard():
    passage = "Take 200 mg only if prescribed. Standard checkup every 12 hours."
    assert safety.ungrounded_dose("You can take 500 mg daily.", passage) is True
    assert safety.ungrounded_dose("Take it 3 times a day.", passage) is True
    assert safety.ungrounded_dose("Take 200 mg as directed.", passage) is False
    assert safety.ungrounded_dose("Rest and drink fluids.", passage) is False