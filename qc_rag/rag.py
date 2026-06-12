from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from .schema import LABEL_COLUMNS, Record
from .text import normalize_text, pair_text, text_similarity


class RagIndex:
    def __init__(self, records: Iterable[Record] = ()) -> None:
        self.records: List[Record] = []
        self.by_pair: Dict[str, Record] = {}
        self.by_post: Dict[str, List[Record]] = defaultdict(list)
        for record in records:
            self.add(record)

    def add(self, record: Record) -> None:
        self.records.append(record)
        self.by_pair[record.normalized_pair] = record
        self.by_post[record.normalized_post].append(record)

    def replace_or_add(self, record: Record) -> None:
        key = record.normalized_pair
        self.records = [r for r in self.records if r.normalized_pair != key and r.id != record.id]
        self.by_pair = {}
        self.by_post = defaultdict(list)
        for existing in self.records:
            self.by_pair[existing.normalized_pair] = existing
            self.by_post[existing.normalized_post].append(existing)
        self.add(record)

    def exact(self, post: str, comment: str) -> Optional[Record]:
        return self.by_pair.get(normalize_text(pair_text(post, comment)))

    def near_same_post(self, post: str, comment: str, threshold: float = 0.94) -> Optional[Tuple[Record, float]]:
        post_key = normalize_text(post)
        best: Optional[Record] = None
        best_score = 0.0
        for record in self.by_post.get(post_key, []):
            score = text_similarity(comment, record.row.get("comment", ""))
            if score > best_score:
                best = record
                best_score = score
        if best and best_score >= threshold:
            return best, best_score
        return None

    def retrieve(self, post: str, comment: str, top_k: int = 8) -> List[Tuple[Record, float]]:
        pair = pair_text(post, comment)
        scored: List[Tuple[Record, float]] = []
        for record in self.records:
            pair_score = text_similarity(pair, record.normalized_pair)
            post_score = text_similarity(post, record.row.get("postText", ""))
            comment_score = text_similarity(comment, record.row.get("comment", ""))
            score = (0.62 * pair_score) + (0.23 * post_score) + (0.15 * comment_score)
            scored.append((record, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def label_agreement(neighbors: List[Tuple[Record, float]]) -> Tuple[Dict[str, str], float]:
        if not neighbors:
            return {}, 0.0
        labels: Dict[str, str] = {}
        confidences: List[float] = []
        total = sum(max(score, 0.001) for _, score in neighbors)
        for col in LABEL_COLUMNS:
            weighted = Counter()
            for record, score in neighbors:
                value = record.row.get(col, "")
                if value:
                    weighted[value] += max(score, 0.001)
            if not weighted:
                labels[col] = ""
                confidences.append(0.0)
            else:
                value, weight = weighted.most_common(1)[0]
                labels[col] = value
                confidences.append(weight / total)
        return labels, sum(confidences) / len(confidences)
