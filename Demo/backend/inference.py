
import re


# Temporary dictionary for testing the API.
# Will be replaced with actual model inference.
MOCK_DICTIONARY = {
    "mar7aba": "مرحبا",
    "kifak": "كيفك",
    "ana": "أنا",
    "ba7eb": "بحب",
    "lebnen": "لبنان",
    "shou": "شو",
    "3am": "عم",
    "ta3mol": "تعمل",
    "lyom": "اليوم",
    "7abibi": "حبيبي",
    "bade": "بدي",
    "rou7": "روح",
    "be7ke": "بحكي",
    "ya": "يا",
}


def transliterate_word(word: str) -> str:
    return MOCK_DICTIONARY.get(word.lower(), word)


def transliterate_sentence(text: str) -> str:
    return re.sub(
        r"[a-zA-Z0-9]+",
        lambda match: transliterate_word(match.group()),
        text
    )
