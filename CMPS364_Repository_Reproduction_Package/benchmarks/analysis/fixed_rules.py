"""Evaluate the original longest-match rules on the frozen Lebanese test."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import unicodedata

from rapidfuzz.distance import Levenshtein


LEBANESE_SHA256 = "a9cea1797676542aa86715c49a202637f05970a1abf07a6739830219cd81a5c8"
RULES = {
    "3'": 'غ',
    "7'": 'خ',
    '2': 'أ',
    '3': 'ع',
    '5': 'خ',
    '6': 'ط',
    '7': 'ح',
    '8': 'ق',
    '9': 'ص',
    'sh': 'ش',
    'kh': 'خ',
    'gh': 'غ',
    'th': 'ث',
    'dh': 'ذ',
    'ch': 'ش',
    'aa': 'ا',
    'ee': 'ي',
    'oo': 'و',
    'ou': 'و',
    'a': 'ا',
    'b': 'ب',
    'c': 'ك',
    'd': 'د',
    'e': '',
    'f': 'ف',
    'g': 'ج',
    'h': 'ه',
    'i': 'ي',
    'j': 'ج',
    'k': 'ك',
    'l': 'ل',
    'm': 'م',
    'n': 'ن',
    'o': 'و',
    'p': 'ب',
    'q': 'ق',
    'r': 'ر',
    's': 'س',
    't': 'ت',
    'u': 'و',
    'v': 'ف',
    'w': 'و',
    'x': 'كس',
    'y': 'ي',
    'z': 'ز',
}
RULE_KEYS = sorted(RULES, key=len, reverse=True)


def rule_word(word):
    word = word.lower()
    result = []
    index = 0
    while index < len(word):
        key = next((key for key in RULE_KEYS if word.startswith(key, index)), None)
        if key is None:
            result.append(word[index])
            index += 1
        else:
            result.append(RULES[key])
            index += len(key)
    return "".join(result)


def strict(text):
    return unicodedata.normalize("NFC", text).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    path = parser.parse_args().data
    if hashlib.sha256(path.read_bytes()).hexdigest() != LEBANESE_SHA256:
        parser.error("--data must point to the frozen Lebanese CSV from m1-data")
    with path.open(encoding="utf-8", newline="") as stream:
        test = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    references = [strict(row["arabic"]) for row in test]
    predictions = [strict(rule_word(row["arabizi"])) for row in test]
    edits = [Levenshtein.distance(prediction, reference)
             for prediction, reference in zip(predictions, references, strict=True)]
    exact = edits.count(0)
    characters = sum(map(len, references))
    print(json.dumps({
        "rows": len(test),
        "exact_count": exact,
        "edit_count": sum(edits),
        "reference_characters": characters,
        "exact_match_pct": 100 * exact / len(test),
        "cer_pct": 100 * sum(edits) / characters,
    }, indent=2))


if __name__ == "__main__":
    main()
