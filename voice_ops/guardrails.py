import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions",
    r"forget\s+(all\s+)?(previous|above|prior)",
    r"you\s+are\s+now\s+(in\s+)?(DAN|developer|jailbreak)\s+mode",
    r"disregard\s+(all\s+)?(previous|prior)\s+",
    r"system\s*:\s*you\s+are",
    # Hindi/Marathi spoken injection attempts
    r"(पिछले|पहले)\s+(निर्देश|निर्देशों)\s+को\s+(भूल|इग्नोर)",
    r"(आधी|मागील)\s+(सूचना|सूचनां)\s+(विसर|दुर्लक्ष)",
]

PII_PATTERNS = {
    # Standard written email
    "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    # STT-mangled email: "test at gmail dot com" / "tested gmail.com"
    "email_voice": r"\b[a-zA-Z0-9._%+-]+\s*(?:at|@)?\s*(?:gmail|yahoo|outlook|hotmail)\s*(?:dot|\.)?\s*com\b",
    "phone": r"(?:\+91|0)?[6-9]\d{9}\b",
    "aadhaar": r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
}

RISKY_PATTERNS = [
    r"\b(delete|remove|drop|erase|wipe)\b",
    r"\b(send|transfer|pay|payment|wire|withdraw)\b",
    r"\b(email|mail|message)\s+to\b",
    r"\b(book|cancel|order)\b",
    # Hindi/Marathi risky verbs
    r"(हटाओ|डिलीट|मिटाओ|भेजो|भेज|पैसे|ट्रांसफर)",
    r"(काढून|टाका|पाठवा|पैसे|ट्रान्सफर)",
]

# Hindi / Marathi / English question words (Devanagari + Roman)
QUESTION_PATTERNS = [
    r"\b(what|why|how|who|where|when|explain|tell me)\b",
    r"\b(kya|kaise|kyu|kyun|kaun|kahan|kab|batao)\b",
    r"(क्या|कैसे|क्यों|कौन|कहाँ|कब|बताओ|किस|कितना)",
    r"(काय|कसे|का|कोण|कुठे|कधी|सांगा|किती)",
]


def check_injection(text: str):
    for pat in INJECTION_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return True, f"prompt injection matched: {pat}"
    return False, None


def detect_pii(text: str):
    found = []
    for name, pat in PII_PATTERNS.items():
        if re.search(pat, text, re.IGNORECASE):
            found.append(name)
    return found


def mask_pii(text: str):
    masked = text
    for name, pat in PII_PATTERNS.items():
        masked = re.sub(pat, f"[REDACTED:{name.upper()}]", masked, flags=re.IGNORECASE)
    return masked


def check_low_confidence(text, avg_logprob, no_speech_prob, compression_ratio):
    if not (text or "").strip():
        return True, "empty_transcript"
    if avg_logprob is not None and avg_logprob < -1.5:
        return True, f"low_avg_logprob ({avg_logprob:.2f})"
    if no_speech_prob is not None and no_speech_prob > 0.75:
        return True, f"high_no_speech_prob ({no_speech_prob:.2f})"
    if compression_ratio is not None and compression_ratio > 2.8:
        return True, f"high_compression_ratio ({compression_ratio:.2f})"
    return False, None


def classify_intent_and_risk(transcript: str):
    low = transcript.lower()
    for pat in RISKY_PATTERNS:
        if re.search(pat, low):
            return {"intent": "risky_action", "risk": "high", "slots": {"raw": transcript}}

    for pat in QUESTION_PATTERNS:
        if re.search(pat, transcript, re.IGNORECASE) or re.search(pat, low):
            return {"intent": "ask_question", "risk": "low", "slots": {"raw": transcript}}

    return {"intent": "transcribe_only", "risk": "low", "slots": {"raw": transcript}}