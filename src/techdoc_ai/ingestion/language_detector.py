
import re


ARABIC_PATTERN = re.compile(r"[\u0600-\u06FF]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")

ARABIC_THRESHOLD = 0.80
ENGLISH_THRESHOLD = 0.80


def analyze_language(text: str) -> dict:
    """
    Analyze Arabic and Latin character proportions.
    """

    arabic_count = len(ARABIC_PATTERN.findall(text))
    latin_count = len(LATIN_PATTERN.findall(text))

    total_letters = arabic_count + latin_count

    if total_letters == 0:
        return {
            "language": "unknown",
            "arabic_count": arabic_count,
            "latin_count": latin_count,
            "arabic_ratio": 0.0,
            "english_ratio": 0.0,
        }

    arabic_ratio = arabic_count / total_letters
    english_ratio = latin_count / total_letters

    if arabic_ratio >= ARABIC_THRESHOLD:
        language = "arabic"
    elif english_ratio >= ENGLISH_THRESHOLD:
        language = "english"
    else:
        language = "mixed"

    return {
        "language": language,
        "arabic_count": arabic_count,
        "latin_count": latin_count,
        "arabic_ratio": arabic_ratio,
        "english_ratio": english_ratio,
    }


def detect_language(text: str) -> str:
    """
    Return the dominant language classification.
    """

    return analyze_language(text)["language"]
