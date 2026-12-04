"""Label definitions and filename -> label mapping for the NSL23 videos."""
import re
import unicodedata

# 36 consonants + 13 vowels, in display order. (letter, romanization, kind)
CONSONANTS = [
    ("क", "ka"), ("ख", "kha"), ("ग", "ga"), ("घ", "gha"), ("ङ", "nga"),
    ("च", "cha"), ("छ", "chha"), ("ज", "ja"), ("झ", "jha"), ("ञ", "yna"),
    ("ट", "ṭa"), ("ठ", "ṭha"), ("ड", "ḍa"), ("ढ", "ḍha"), ("ण", "ṇa"),
    ("त", "ta"), ("थ", "tha"), ("द", "da"), ("ध", "dha"), ("न", "na"),
    ("प", "pa"), ("फ", "pha"), ("ब", "ba"), ("भ", "bha"), ("म", "ma"),
    ("य", "ya"), ("र", "ra"), ("ल", "la"), ("व", "wa"),
    ("श", "sha"), ("ष", "ṣha"), ("स", "sa"), ("ह", "ha"),
    ("क्ष", "ksha"), ("त्र", "tra"), ("ज्ञ", "gya"),
]
VOWELS = [
    ("अ", "a"), ("आ", "aa"), ("इ", "i"), ("ई", "ii"), ("उ", "u"), ("ऊ", "uu"),
    ("ऋ", "ri"), ("ए", "e"), ("ऐ", "ai"), ("ओ", "o"), ("औ", "au"), ("अं", "am"), ("अः", "ah"),
]
LETTERS = [(l, r, "consonant") for l, r in CONSONANTS] + [(l, r, "vowel") for l, r in VOWELS]
INDEX = {l: i for i, (l, _, _) in enumerate(LETTERS)}

# Romanized file names used by the dataset authors (S1-S3).
# DA/DAA etc. follow the NSL23 convention: retroflex first, dental second;
# T_SHA = talabya श, M_SHA = murdhanya ष, D_SHA = dantya स.
ROMAN = {
    "KA": "क", "KHA": "ख", "GA": "ग", "GHA": "घ", "NGA": "ङ", "CHA": "च", "CHHA": "छ",
    "JA": "ज", "JHA": "झ", "YAN": "ञ", "TA": "ट", "THA": "ठ", "DA": "ड", "DHA": "ढ",
    "NA": "ण", "TAA": "त", "THAA": "थ", "DAA": "द", "DHAA": "ध", "NAA": "न",
    "PA": "प", "PHA": "फ", "BA": "ब", "BHA": "भ", "MA": "म", "YA": "य", "RA": "र",
    "LA": "ल", "WA": "व", "T_SHA": "श", "M_SHA": "ष", "D_SHA": "स", "D_SA": "स",
    "HA": "ह", "KSHA": "क्ष", "K_SHA": "क्ष", "TRA": "त्र", "GYA": "ज्ञ",
    # vowels
    "A": "अ", "AA": "आ", "I": "इ", "II": "ई", "U": "उ", "UU": "ऊ", "RE": "ऋ",
    "E": "ए", "AI": "ऐ", "O": "ओ", "AU": "औ", "AM": "अं", "AH": "अः",
}

# Signers filmed as hand close-ups (S7, S8, S10, S11, S12) used a different spelling.
CLOSEUP_SIGNERS = {"S7", "S8", "S10", "S11", "S12"}
# Signer S7 (and the other close-up signers) used a different spelling. Unambiguous ones are mapped here;
# the ambiguous pairs (D/DA, T/TA, N/NA, SHA/SHHA, THA/THH, DHA/DHHA) are
# resolved from the data in train.py and reported there.
S7_ROMAN = {
    "BA": "ब", "BHA": "भ", "CHA": "च", "CHHA": "छ", "FA": "फ", "GA": "ग", "GHA": "घ",
    "GYA": "ज्ञ", "HA": "ह", "JA": "ज", "JHA": "झ", "KA": "क", "KHA": "ख", "KSH": "क्ष",
    "LA": "ल", "MA": "म", "NGA": "ङ", "ANGA": "ङ", "NYA": "ञ", "PA": "प", "RA": "र", "SA": "स",
    "TRA": "त्र", "WA": "व", "YA": "य",
}
S7_AMBIGUOUS = {
    "D": ("ड", "द"), "DA": ("ड", "द"), "DHA": ("ढ", "ध"), "DHHA": ("ढ", "ध"),
    "T": ("ट", "त"), "TA": ("ट", "त"), "THA": ("ठ", "थ"), "THH": ("ठ", "थ"), "THHA": ("ठ", "थ"),
    "N": ("ण", "न"), "NA": ("ण", "न"), "SHA": ("श", "ष"), "SHHA": ("श", "ष"),
}


def parse(path):
    """Return (signer, letter_or_None, ambiguous_pair_or_None) for a video path."""
    name = unicodedata.normalize("NFC", path.rsplit("/", 1)[-1].rsplit(".", 1)[0])
    m = re.match(r"S(\d+)_(.+)$", name)
    if not m:
        return None, None, None
    signer, key = f"S{m.group(1)}", m.group(2)
    if re.search(r"[ऀ-ॿ]", key):  # Devanagari file name
        key = key.replace("अा", "आ")
        return signer, (key if key in INDEX else None), None
    key = key.upper()
    if signer in CLOSEUP_SIGNERS:
        if key in S7_ROMAN:
            return signer, S7_ROMAN[key], None
        return signer, None, S7_AMBIGUOUS.get(key)
    return signer, ROMAN.get(key), None
