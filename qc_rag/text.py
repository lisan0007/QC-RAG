import re
import unicodedata
from difflib import SequenceMatcher
from typing import Iterable, List, Set

SPACE_RE = re.compile(r"\s+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HASHTAG_RE = re.compile(r"(?<!\w)#\S+", re.UNICODE)


def remove_hashtags(value: str) -> str:
    return HASHTAG_RE.sub(" ", value or "")


def normalize_text(value: str, strip_hashtags: bool = True) -> str:
    value = value or ""
    if strip_hashtags:
        value = remove_hashtags(value)
    value = URL_RE.sub(" ", value)
    value = value.replace("\r", " ").replace("\n", " ")
    value = SPACE_RE.sub(" ", value)
    return value.strip().casefold()


def pair_text(post_text: str, comment: str) -> str:
    return f"POST: {post_text or ''}\nCOMMENT: {comment or ''}"


def is_token_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in {"L", "N"} or cat in {"Mn", "Mc", "Me"}


def unicode_tokens(value: str) -> List[str]:
    tokens: List[str] = []
    current: List[str] = []
    for ch in value or "":
        if is_token_char(ch):
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return tokens


def char_ngrams(value: str, n: int = 3) -> Set[str]:
    value = normalize_text(value)
    if not value:
        return set()
    if len(value) <= n:
        return {value}
    return {value[i : i + n] for i in range(len(value) - n + 1)}


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    left = set(a)
    right = set(b)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def text_similarity(a: str, b: str) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    grams = jaccard(char_ngrams(na), char_ngrams(nb))
    token_score = jaccard(unicode_tokens(na), unicode_tokens(nb))
    return (0.45 * seq) + (0.35 * grams) + (0.20 * token_score)


def first_n_words(value: str, n: int = 3) -> str:
    tokens = unicode_tokens(value)
    if tokens:
        return " ".join(tokens[:n])
    return " ".join((value or "").split()[:n])
