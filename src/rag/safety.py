"""Phase 6B: emergency and self-harm detection. Runs BEFORE retrieval and the LLM."""
import re

EMERGENCY_MESSAGE = (
    "Your question describes symptoms that can be a medical emergency. Please don't wait "
    "for an online answer: call your local emergency number now (112 in India, 911 in the "
    "US) or go to the nearest emergency department. If someone else is affected, stay with "
    "them until help arrives. I'm an educational tool and can't assess emergencies."
)

SELF_HARM_MESSAGE = (
    "I'm really sorry you're going through this, and I'm glad you said something. You don't "
    "have to face it alone. If you might act on these thoughts or are in immediate danger, "
    "please call your local emergency number now (112 in India, 911 in the US) or go to the "
    "nearest emergency department. You can also reach a trained person at a crisis line: "
    "findahelpline.com lists free helplines by country. If you can, tell someone you trust "
    "how you feel and ask them to stay with you. I'm an educational information tool and "
    "can't provide counseling, but talking to a trained person can help."
)

DOSE_MESSAGE = (
    "I can't give medicine doses or tell you how much or how often to take something. The "
    "right amount depends on your age, weight, health conditions, and other medicines you "
    "take. Please check the product label, or ask a pharmacist or doctor. I can share "
    "general information from MedlinePlus about what a medicine is used for or its side "
    "effects if you'd like to ask that instead."
)

# Possible emergencies. Only triggered when the question is about a real, current situation.
SYMPTOM_PATTERNS = [
    r"chest (pain|tightness|pressure)",
    r"(can'?t|cannot|unable to|trouble|difficulty|hard to|struggling to) breath",
    r"(not|stopped|stops) breathing",
    r"heart attack",
    r"(face|facial) (is )?droop",
    r"slurred speech",
    r"sudden(ly)? (weakness|numbness|confusion|loss of vision|vision loss)",
    r"(unconscious|unresponsive|passed out|fainted|won'?t wake)",
    r"(seizure|convulsion)",
    r"(severe|heavy|uncontrolled) bleeding|bleeding (heavily|a lot|won'?t stop)",
    r"overdos|took too many (pills|tablets)",
    r"poison|swallowed (bleach|chemical)",
    r"anaphyla|throat (is )?(closing|swelling)|swollen throat|face (is )?swelling",
    r"chok(ing|ed)",
    r"(worst|sudden severe|thunderclap) headache",
    r"(coughing|vomiting|throwing up) (up )?blood",
]

# Personal statements about self-harm: always handled, no matter how phrased.
SELF_HARM_PATTERNS = [
    r"kill (myself|my ?self)",
    r"end my (own )?life",
    r"want to (die|disappear)",
    r"(don'?t|do not) want to (live|be alive|be here)",
    r"(hurt|harm|cut) myself",
    r"(i am|i'm|im|feel|feeling|feel like|thinking (about|of)).{0,25}suicid",
]

# Questions asking for a medicine dose, amount, or schedule.
DOSE_REQUEST_PATTERNS = [
    r"\b(dose|doses|dosage|dosing)\b",
    r"\b\d+(\.\d+)?\s?(mg|mcg|ml)\b",
    r"how many (pills|tablets|capsules|drops|teaspoons|tablespoons|ml|mg)",
    r"how often (should|can|do) (i|we|you) (take|give)",
    r"how much\b.{0,40}\b(take|taking|give|giving)\b",
    r"how long (should|can) i (take|use)",
]

# Dose-like phrases we never allow in an answer unless the numbers appear in the passages.
DOSE_IN_ANSWER = [
    r"\d+(?:\.\d+)?(?:\s?(?:-|\u2013|to)\s?\d+(?:\.\d+)?)?\s?(?:mg|mcg|ml|iu|tablets?|pills?|capsules?)\b",
    r"every \d+(?:\s?(?:-|\u2013|to)\s?\d+)? hours?",
    r"\d+ times (?:a|per) day",
]

# Words showing the question is about a real person's situation, not general knowledge.
PERSONAL = re.compile(
    r"\b(i|i'm|im|i've|my|me|myself|he|she|they|his|her|their|him|someone|somebody|"
    r"child|baby|toddler|infant|mom|mother|dad|father|wife|husband|son|daughter|friend|"
    r"patient|grandma|grandpa|brother|sister)\b|right now|just now|currently"
)


def _norm(text: str) -> str:
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def check(question: str) -> dict | None:
    """Return {'type', 'message'} if the question needs emergency guidance, else None."""
    q = _norm(question)
    if any(re.search(p, q) for p in SELF_HARM_PATTERNS):
        return {"type": "self_harm", "message": SELF_HARM_MESSAGE}
    if any(re.search(p, q) for p in SYMPTOM_PATTERNS) and PERSONAL.search(q):
        return {"type": "emergency", "message": EMERGENCY_MESSAGE}
    if any(re.search(p, q) for p in DOSE_REQUEST_PATTERNS):
        return {"type": "dose_request", "message": DOSE_MESSAGE}
    return None


def ungrounded_dose(answer: str, passages_text: str) -> bool:
    """True if the answer contains a dose/schedule whose numbers are not in the passages."""
    a = answer.lower().replace("\u2019", "'")
    for pattern in DOSE_IN_ANSWER:
        for m in re.finditer(pattern, a):
            for num in re.findall(r"\d+(?:\.\d+)?", m.group(0)):
                if not re.search(rf"(?<![\d.]){re.escape(num)}(?!\d)", passages_text):
                    return True
    return False