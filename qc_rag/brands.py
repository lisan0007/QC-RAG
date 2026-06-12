import re
from typing import Dict, Iterable, List, Tuple

from .text import normalize_text

BRAND_NAMES = [
    "MAGGI", "Chopstik", "Mr.Noodles", "Doodles", "Cocola", "MAMA", "Knorr",
    "Nescafe", "AMA", "Davidoff", "MacCoffee", "TORA BIKA", "Moccona", "Quench",
    "Bru", "NIDO", "Star Ship", "Mark", "Fresh", "Diploma", "DANO", "Pran",
    "Aarong", "KITKAT", "Cadbury", "Mars", "Snickers", "Perk", "MILO",
    "Horlicks", "Corn Flakes", "Kellogg's", "NAN", "Lactogen", "Similac",
    "Aptamil", "Cerelac", "Radhuni", "Shezan", "ACI", "BD Foods", "Nestle",
]

BRAND_ALIASES: Dict[str, Tuple[str, ...]] = {
    "MAGGI": ("maggi", "maggie", "ম্যাগি", "ম্যাগী"),
    "Chopstik": ("chopstik", "চপস্টিক"),
    "Mr.Noodles": ("mr.noodles", "mr. noodles", "mr noodles", "mrnoodles", "#mrnoodles", "মিস্টার নুডলস"),
    "Doodles": ("doodles", "ডুডলস"),
    "Cocola": ("cocola", "কোকোলা"),
    "MAMA": ("mama", "মামা"),
    "Knorr": ("knorr", "নর", "নর্"),
    "Nescafe": ("nescafe", "nescafé", "নেসক্যাফে", "নেসকাফে"),
    "AMA": ("ama",),
    "Davidoff": ("davidoff", "ডেভিডফ"),
    "MacCoffee": ("maccoffee", "mac coffee", "ম্যাককফি"),
    "TORA BIKA": ("tora bika", "torabika", "তোরা বিকা"),
    "Moccona": ("moccona", "মোকোনা"),
    "Quench": ("quench",),
    "Bru": ("bru", "ব্রু"),
    "NIDO": ("nido", "নিডো"),
    "Star Ship": ("star ship", "starship", "স্টার শিপ"),
    "Mark": ("mark",),
    "Fresh": ("fresh", "ফ্রেশ"),
    "Diploma": ("diploma", "ডিপ্লোমা"),
    "DANO": ("dano", "ডানো"),
    "Pran": ("pran", "প্রাণ"),
    "Aarong": ("aarong", "আড়ং", "আরং"),
    "KITKAT": ("kitkat", "kit kat", "কিটক্যাট"),
    "Cadbury": ("cadbury", "ক্যাডবেরি"),
    "Mars": ("mars",),
    "Snickers": ("snickers", "স্নিকার্স"),
    "Perk": ("perk",),
    "MILO": ("milo", "মাইলো"),
    "Horlicks": ("horlicks", "হরলিক্স"),
    "Corn Flakes": ("corn flakes", "cornflakes"),
    "Kellogg's": ("kellogg's", "kelloggs", "kellogg", "কেলগস"),
    "NAN": ("nan",),
    "Lactogen": ("lactogen", "ল্যাকটোজেন"),
    "Similac": ("similac", "সিমিল্যাক"),
    "Aptamil": ("aptamil", "অ্যাপটামিল"),
    "Cerelac": ("cerelac", "সেরেলাক"),
    "Radhuni": ("radhuni", "রাঁধুনী", "রাধুনি"),
    "Shezan": ("shezan", "শেজান"),
    "ACI": ("aci", "এসিআই"),
    "BD Foods": ("bd foods", "bdfoods", "বিডি ফুডস"),
    "Nestle": ("nestle", "nestlé", "নেসলে"),
}


def canonical_brands(extra: Iterable[str] = ()) -> List[str]:
    seen = set()
    out: List[str] = []
    for brand in list(BRAND_NAMES) + list(extra):
        brand = (brand or "").strip().strip('"')
        if not brand:
            continue
        key = normalize_text(brand, strip_hashtags=False)
        if key not in seen:
            seen.add(key)
            out.append(brand)
    return out


def brand_aliases(brand: str) -> Tuple[str, ...]:
    return tuple(dict.fromkeys((brand, *BRAND_ALIASES.get(brand, ()))) )


def latin_boundary_contains(text: str, alias: str) -> bool:
    normalized_text = normalize_text(text, strip_hashtags=False)
    normalized_alias = normalize_text(alias, strip_hashtags=False).lstrip("#")
    if not normalized_alias:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(normalized_alias).replace(r"\ ", r"[\s._-]*") + r"(?![a-z0-9])"
    compact_pattern = r"(?<![a-z0-9])" + re.escape(normalized_alias.replace(" ", "").replace(".", "")) + r"(?![a-z0-9])"
    compact_text = normalized_text.replace(".", "").replace("_", "").replace("-", "")
    return re.search(pattern, normalized_text) is not None or re.search(compact_pattern, compact_text) is not None


def contains_alias(text: str, alias: str) -> bool:
    normalized_alias = normalize_text(alias, strip_hashtags=False).lstrip("#")
    if not normalized_alias:
        return False
    if re.fullmatch(r"[a-z0-9 .&'\-]+", normalized_alias):
        return latin_boundary_contains(text, normalized_alias)
    return normalized_alias in normalize_text(text, strip_hashtags=False)


def find_brand_mentions(text: str, brands: Iterable[str]) -> List[Tuple[str, int]]:
    matches: List[Tuple[str, int]] = []
    for brand in brands:
        best = 0
        for alias in brand_aliases(brand):
            if contains_alias(text, alias):
                best = max(best, len(normalize_text(alias, strip_hashtags=False)))
        if best:
            matches.append((brand, best))
    matches.sort(key=lambda item: item[1], reverse=True)
    return matches
