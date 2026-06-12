from dataclasses import dataclass, field
from typing import Dict, List


OUTPUT_COLUMNS = [
    "id",
    "postText",
    "comment",
    "subBrandName",
    "sentiment",
    "category",
    "subCategory",
    "emotion",
    "profileTag",
    "checkerId",
    "keyword",
]

LABEL_COLUMNS = [
    "subBrandName",
    "sentiment",
    "category",
    "subCategory",
    "emotion",
    "profileTag",
]


@dataclass(frozen=True)
class Record:
    row: Dict[str, str]
    normalized_post: str
    normalized_comment: str
    normalized_pair: str

    @property
    def id(self) -> str:
        return self.row.get("id", "")


@dataclass
class AnnotationResult:
    row: Dict[str, str]
    source: str
    confidence: float
    reason: str
    neighbors: List[Dict[str, str]] = field(default_factory=list)
    learned: bool = False
    skipped: bool = False
