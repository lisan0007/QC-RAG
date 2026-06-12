import json
import os
import time
import uuid
from typing import Dict, List

from .text import normalize_text, pair_text, text_similarity


class FeedbackMemory:
    def __init__(self, path: str) -> None:
        self.path = path
        self.items: List[Dict[str, str]] = []
        self.load()

    def load(self) -> None:
        self.items = []
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item["normalized_pair"] = normalize_text(pair_text(item.get("postText", ""), item.get("comment", "")))
                self.items.append(item)

    def add(self, item: Dict[str, str]) -> None:
        teaching_note = (item.get("teachingNote") or "").strip()
        if not teaching_note:
            return
        stored = {
            "id": item.get("feedbackId") or str(uuid.uuid4()),
            "createdAt": str(int(time.time())),
            "postText": item.get("postText", ""),
            "comment": item.get("comment", ""),
            "corrected": item.get("corrected", {}),
            "previous": item.get("previous", {}),
            "teachingNote": teaching_note,
        }
        stored["normalized_pair"] = normalize_text(pair_text(stored["postText"], stored["comment"]))
        self.items.append(stored)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        serializable = {k: v for k, v in stored.items() if k != "normalized_pair"}
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(serializable, ensure_ascii=False) + "\n")

    def search(self, post_text: str, comment: str, top_k: int = 4) -> List[Dict[str, str]]:
        query = pair_text(post_text, comment)
        scored = []
        for item in self.items:
            score = text_similarity(query, item.get("normalized_pair", ""))
            comment_score = text_similarity(comment, item.get("comment", ""))
            final_score = (0.72 * score) + (0.28 * comment_score)
            scored.append((item, final_score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        results = []
        for item, score in scored[:top_k]:
            if score < 0.20:
                continue
            results.append({
                "similarity": round(score, 3),
                "postText": item.get("postText", ""),
                "comment": item.get("comment", ""),
                "corrected": item.get("corrected", {}),
                "previous": item.get("previous", {}),
                "teachingNote": item.get("teachingNote", ""),
            })
        return results
