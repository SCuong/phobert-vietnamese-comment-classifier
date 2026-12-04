"""
Text preprocessing and linguistic feature extraction for Vietnamese social media comments.
Includes word segmentation (PyVi) and non-destructive social media normalization.
"""

import re
import unicodedata
from typing import Any, Dict, List

# Deterministic Vietnamese word segmenter
try:
    from pyvi import ViTokenizer

    PYVI_AVAILABLE = True
except ImportError:
    ViTokenizer = None
    PYVI_AVAILABLE = False

# Common Vietnamese social media abbreviations and slang patterns
SLANG_PATTERNS = [
    r"\b(ko|k|hok|hổng|kh|hem|hơm)\b",  # không
    r"\b(dc|đc)\b",  # được
    r"\b(cx|cux)\b",  # cũng
    r"\b(mik|mk|m|t|tao|tui)\b",  # mình, mày, tao, tôi
    r"\b(mn|mng)\b",  # mọi người
    r"\b(j|gì|gi|dzì)\b",  # gì
    r"\b(v|z|vậy|dậy)\b",  # vậy
    r"\b(vcl|vl|cl|vkl|đcm|dcm|đm|dm|vđ|vler)\b",  # slang / profanity acronyms
    r"\b(ae|ae\s+ơi)\b",  # anh em
    r"\b(bt|bít)\b",  # biết
    r"\b(ng|ngừi)\b",  # người
    r"\b(nhi|nhiều|nhìu)\b",  # nhiều
    r"\b(nha|nhe|nhé|nè|nhé)\b",  # modal particles
    r"\b(hic|haizz|haiz|huhu|hehe|haha|hihi|hoho|kakaka)\b",  # sound / emotive
    r"\b(ib|inbox|rep|check|fl|follow|sub|view|clip|vid)\b",  # social tech loanwords
]

# Common Vietnamese toxic / profanity lexicon terms
PROFANITY_LEXICON = {
    "đụ",
    "đụ má",
    "đĩ",
    "đĩ mẹ",
    "chó",
    "chó chết",
    "lồn",
    "cặc",
    "buồi",
    "địt",
    "địt mẹ",
    "ngu",
    "óc chó",
    "thằng điên",
    "con điên",
    "đồ khốn",
    "khốn nạn",
    "rác rưởi",
    "mất dạy",
    "hãm lồn",
    "hãm",
    "vcl",
    "vkl",
    "vl",
    "cl",
    "đm",
    "dcm",
    "đcm",
}

# Regex to detect emoji (Unicode ranges for emoticons, symbols, pictographs)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags (iOS)
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U0001FA70-\U0001FAFF"  # symbols and pictographs extended-a
    "]+",
    flags=re.UNICODE,
)

# Vietnamese vowels with diacritics
VIETNAMESE_DIACRITICS = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
    re.IGNORECASE,
)


def normalize_text_for_dedup(text: str) -> str:
    """
    Standardize text strictly for deduplication auditing:
    - Unicode NFC normalization
    - Lowercase
    - Strip leading/trailing whitespace
    - Collapse multiple whitespace to single space
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def segment_vietnamese(text: str) -> str:
    """
    Perform deterministic Vietnamese word segmentation using PyVi.
    Compounds words using underscores (e.g. 'học_sinh', 'cảm_ơn') as required by PhoBERT.
    Preserves punctuation, emojis, and social media text.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    text = unicodedata.normalize("NFC", text.strip())
    if PYVI_AVAILABLE and ViTokenizer is not None:
        return ViTokenizer.tokenize(text)
    # Fallback to whitespace tokenization if segmenter is not available
    return text


def detect_linguistic_phenomena(text: str) -> Dict[str, Any]:
    """
    Extract linguistic and social-media characteristics from a single comment:
    - character length, word length
    - emoji presence and count
    - URL presence
    - uppercase ratio
    - Vietnamese diacritics presence
    - slang / abbreviations presence
    - profanity presence
    """
    if not isinstance(text, str):
        text = ""

    norm_text = unicodedata.normalize("NFC", text.strip())
    words = norm_text.split()
    word_count = len(words)
    char_count = len(norm_text)

    # 1. Emoji detection
    emojis = EMOJI_PATTERN.findall(norm_text)
    emoji_count = len(emojis)

    # 2. URL detection
    has_url = bool(re.search(r"https?://\S+|www\.\S+", norm_text, re.IGNORECASE))

    # 3. Uppercase ratio
    letters = [c for c in norm_text if c.isalpha()]
    upper_count = sum(1 for c in letters if c.isupper())
    upper_ratio = (upper_count / len(letters)) if letters else 0.0
    is_all_caps = upper_ratio > 0.6 and len(letters) >= 4

    # 4. Vietnamese diacritics check
    has_diacritics = bool(VIETNAMESE_DIACRITICS.search(norm_text))
    # Words with only ascii letters (no diacritics)
    has_no_diacritics = not has_diacritics and any(c.isalpha() for c in norm_text)

    # 5. Social media slang / abbreviations
    lower_text = norm_text.lower()
    slang_detected: List[str] = []
    for pattern in SLANG_PATTERNS:
        matches = re.findall(pattern, lower_text)
        if matches:
            slang_detected.extend(matches if isinstance(matches[0], str) else [m[0] for m in matches])

    # 6. Profanity / toxic terms
    profanity_detected: List[str] = []
    for term in PROFANITY_LEXICON:
        if re.search(r"\b" + re.escape(term) + r"\b", lower_text):
            profanity_detected.append(term)

    return {
        "char_len": char_count,
        "word_len": word_count,
        "has_emoji": emoji_count > 0,
        "emoji_count": emoji_count,
        "has_url": has_url,
        "is_all_caps": is_all_caps,
        "has_diacritics": has_diacritics,
        "has_no_diacritics": has_no_diacritics,
        "has_slang": len(slang_detected) > 0,
        "slang_count": len(slang_detected),
        "has_profanity": len(profanity_detected) > 0,
        "profanity_count": len(profanity_detected),
        "is_short": word_count <= 3,
    }
