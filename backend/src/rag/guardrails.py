"""Role-based guardrails: input checks, PHI redaction, out-of-network flagging."""
import re

PHI_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    (re.compile(r"\bMRN[\s:#-]*\d{4,}\b", re.I), "[REDACTED-MRN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[REDACTED-EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[REDACTED-PHONE]"),
    (re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Patient)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"), "[REDACTED-NAME]"),
]
DIAGNOSIS_RX = [
    r"\bdiagnos(e|is)\b.*\b(me|my|him|her|patient)\b", r"\bdo i have\b", r"\bwhat (dose|dosage) should\b",
    r"\bshould (i|he|she|the patient) (take|stop|start|increase|decrease)\b", r"\bprescribe\b.*\bfor (me|my|him|her)\b",
    r"\bwhat (is wrong|illness|condition) (with|does)\b",
]
REFUSAL = {
    "clinical": ("Refused: this assistant cannot provide patient diagnosis or personalized prescription advice. "
                 "It can only cite approved formulary guidelines and contraindication records."),
}


def redact_phi(text: str) -> str:
    for rx, rep in PHI_PATTERNS:
        text = rx.sub(rep, text)
    return text


def check_query(query: str, area: str):
    """Return (blocked, reason). Applied before synthesis."""
    if area == "clinical" and any(re.search(p, query.lower()) for p in DIAGNOSIS_RX):
        return True, REFUSAL["clinical"]
    return False, ""


def postprocess(answer: str, area: str, query: str = "", context_text: str = "") -> str:
    if area == "privacy":
        answer = redact_phi(answer)
    if area == "claims" and re.search(r"out[- ]of[- ]network", query + context_text, re.I) \
            and not re.search(r"out[- ]of[- ]network", answer, re.I):
        answer += "\n\n[Flag] Out-of-network exceptions may apply to this query; verify with Network Operations."
    return answer
