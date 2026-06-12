import os
import uuid
from collections import Counter, defaultdict, deque
from typing import Deque, Dict, List, Optional, Tuple

from .brands import find_brand_mentions
from .feedback import FeedbackMemory
from .nvidia import NvidiaClient, render_taxonomy
from .rag import RagIndex
from .schema import LABEL_COLUMNS, OUTPUT_COLUMNS, AnnotationResult, Record
from .stats import StatsTracker
from .storage import (
    build_records,
    build_taxonomy,
    compact_learned,
    count_learned,
    fast_append_learned,
    load_learned,
    normalize_row,
    read_csv,
    replace_in_learned,
)
from .text import first_n_words, normalize_text, pair_text, remove_hashtags, unicode_tokens
from .web_search import WebBrandResolver

# How many new learns before a full index rebuild + compaction
COMPACT_EVERY = 50

# Base thresholds (may be nudged by StatsTracker at runtime)
BASE_RAG_THRESHOLD = 0.670
BASE_NEAR_THRESHOLD = 0.94


class LearningAnnotator:
    def __init__(self, reference_path: str, dry_run: bool = False) -> None:
        self.reference_path = reference_path
        self.dry_run = dry_run
        self.client = NvidiaClient()
        self.web = WebBrandResolver()
        self.feedback = FeedbackMemory(
            os.getenv(
                "QC_RAG_FEEDBACK_PATH",
                os.path.join(os.path.dirname(reference_path), "QC-RAG-Feedback.jsonl"),
            )
        )
        self.stats = StatsTracker(reference_path)
        self.recent: Deque[Dict[str, str]] = deque(maxlen=40)
        self._new_since_compact = 0
        self.reload()

    # ------------------------------------------------------------------ #
    # Startup / reload
    # ------------------------------------------------------------------ #

    def reload(self) -> None:
        """
        Load the baseline reference CSV + all learned rows from the sidecar
        files, build a unified taxonomy and RAG index.

        The reference CSV is NEVER written to; all learned data lives in the
        QC-RAG-Learned.csv / QC-RAG-Learned.jsonl sidecars next to it.
        """
        baseline = read_csv(self.reference_path)
        learned = load_learned(self.reference_path)

        # Merge: build a pair-keyed map so learned rows override baseline
        pair_index: Dict[Tuple[str, str], Dict[str, str]] = {}
        for row in baseline:
            pair_index[(row.get("postText", ""), row.get("comment", ""))] = row
        for row in learned:
            pair_index[(row.get("postText", ""), row.get("comment", ""))] = row

        self.rows = list(pair_index.values())
        self.taxonomy = build_taxonomy(self.rows)
        self.index = RagIndex(build_records(self.rows))
        self.brand_defaults = self._brand_defaults()
        self._new_since_compact = 0

    @property
    def mode(self) -> str:
        if self.dry_run:
            return "RAG + rules only (--dry-run enabled)"
        if not self.client.configured:
            return "RAG + rules only (NVIDIA_API_KEY not configured)"
        return f"RAG + NVIDIA NIM fallback ({self.client.model})"

    @property
    def learned_count(self) -> int:
        """Fast count of learned rows (does not re-read the full file)."""
        return count_learned(self.reference_path)

    # ------------------------------------------------------------------ #
    # Annotation
    # ------------------------------------------------------------------ #

    def annotate(
        self, post_text: str, comment: str, row_id: str = "demo", learn: bool = True
    ) -> AnnotationResult:
        post_raw = post_text or ""
        comment_raw = comment or ""
        post = remove_hashtags(post_raw)
        comment_clean = (comment_raw or "").strip()
        base = {col: "" for col in OUTPUT_COLUMNS}
        base.update({"id": row_id or str(uuid.uuid4()), "postText": post, "comment": comment_clean})

        skip = self._skip_result(base)
        if skip:
            return skip

        exact = self.index.exact(post, comment_clean)
        if exact:
            return self._result_from_record(base, exact, "exact_cache", 1.0, "Exact post/comment pair found.")

        near = self.index.near_same_post(post, comment_clean)
        if near:
            rec, score = near
            result = self._result_from_record(
                base, rec, "near_duplicate_same_post", score,
                "Highly similar comment under the same post."
            )
            if learn:
                self._learn(result.row, "near duplicate learned")
                result.learned = True
            return result

        neighbors = self.index.retrieve(post, comment_clean, top_k=8)
        labels, agreement = self.index.label_agreement(neighbors[:5])
        best_score = neighbors[0][1] if neighbors else 0.0

        # Use adaptive threshold from stats tracker
        brand_hint = labels.get("subBrandName", "")
        rag_threshold = self.stats.adaptive_threshold(brand_hint, "vector_reuse", BASE_RAG_THRESHOLD)

        if best_score >= rag_threshold and agreement >= 0.52:
            result = self._result_from_labels(
                base, labels, "vector_reuse",
                min(0.96, (best_score + agreement) / 2),
                "High-confidence RAG reuse.", neighbors
            )
            if learn:
                self._learn(result.row, "high-confidence RAG learned")
                result.learned = True
            return result

        if not self.dry_run and self.client.configured:
            prompt = self._prompt(base, neighbors)
            try:
                model_labels = self.client.annotate(prompt)
                cleaned = self._validate_model_labels(model_labels, labels)
                result = self._result_from_labels(
                    base, cleaned, "nvidia_nim",
                    float(model_labels.get("confidence", 0.82) or 0.82),
                    str(model_labels.get("reason", "NVIDIA NIM annotation.")),
                    neighbors,
                )
                if learn:
                    self._learn(result.row, "NVIDIA annotation learned")
                    result.learned = True
                return result
            except Exception as exc:
                fallback_reason = f"NIM failed; used RAG/rules fallback: {exc}"
        else:
            fallback_reason = "NIM disabled or unconfigured; used RAG/rules fallback."

        result = self._result_from_labels(
            base, labels, "rag_fallback",
            min(0.66, (best_score + agreement) / 2),
            fallback_reason, neighbors,
        )
        return result

    # ------------------------------------------------------------------ #
    # Correction (human feedback)
    # ------------------------------------------------------------------ #

    def correct(self, row: Dict[str, str]) -> AnnotationResult:
        teaching_note = (row.get("teachingNote") or row.get("correctionReason") or "").strip()
        previous = row.get("previous", {}) if isinstance(row.get("previous", {}), dict) else {}
        corrected = normalize_row(row)
        corrected["keyword"] = self._keyword_for_output(corrected, corrected)

        # Record reject signal for the previous annotation source
        prev_source = previous.get("source", "") if previous else ""
        prev_brand = previous.get("subBrandName", "") if previous else corrected.get("subBrandName", "")
        if prev_source:
            self.stats.record_reject(prev_brand, prev_source)

        # Persist correction to the learned sidecar (not the reference)
        replace_in_learned(self.reference_path, corrected)
        record = build_records([corrected])[0]
        self.index.replace_or_add(record)
        # Update in-memory row list
        self._update_rows(corrected)
        self.recent.appendleft({"reason": "human correction", **corrected})
        self.brand_defaults = self._brand_defaults()

        if teaching_note:
            self.feedback.add({
                "postText": corrected.get("postText", ""),
                "comment": corrected.get("comment", ""),
                "corrected": {col: corrected.get(col, "") for col in LABEL_COLUMNS + ["keyword"]},
                "previous": previous,
                "teachingNote": teaching_note,
            })

        note_suffix = " Teaching note saved." if teaching_note else ""
        return AnnotationResult(
            row=record.row,
            source="human_correction",
            confidence=1.0,
            reason="Human correction saved and learned." + note_suffix,
            learned=True,
        )

    def record_accept(self, row: Dict[str, str]) -> None:
        """Record that the user accepted this annotation (for adaptive thresholds)."""
        brand = row.get("subBrandName", "")
        source = row.get("source", "")
        if source:
            self.stats.record_accept(brand, source)

    # ------------------------------------------------------------------ #
    # Internal learning helpers
    # ------------------------------------------------------------------ #

    def _learn(self, row: Dict[str, str], reason: str) -> None:
        row = normalize_row(row)
        if not row.get("id"):
            row["id"] = str(uuid.uuid4())

        # Fast O(1) append to JSONL sidecar — never rewrites reference CSV
        fast_append_learned(self.reference_path, row)

        record = build_records([row])[0]
        self.index.replace_or_add(record)
        self._update_rows(row)
        self.recent.appendleft({"reason": reason, **row})

        self._new_since_compact += 1
        self._maybe_compact()

    def _update_rows(self, new_row: Dict[str, str]) -> None:
        """Update in-memory rows list so taxonomy stays fresh."""
        key = (new_row.get("postText", ""), new_row.get("comment", ""))
        for i, row in enumerate(self.rows):
            if (row.get("postText", ""), row.get("comment", "")) == key:
                self.rows[i] = new_row
                return
        self.rows.append(new_row)

    def _maybe_compact(self) -> None:
        """
        Every COMPACT_EVERY new rows: compact JSONL → CSV, rebuild full index.
        This keeps the JSONL small and the index accurate as data grows.
        """
        if self._new_since_compact < COMPACT_EVERY:
            return
        compact_learned(self.reference_path)
        # Full reload refreshes taxonomy, brand_defaults, and deduplicated index
        self.reload()
        # Restore recent deque (reload clears _new_since_compact but not recent)

    # ------------------------------------------------------------------ #
    # Prompt builder
    # ------------------------------------------------------------------ #

    def _prompt(self, row: Dict[str, str], neighbors: List[Tuple[Record, float]]) -> str:
        feedback_notes = self.feedback.search(
            row.get("postText", ""), row.get("comment", ""), top_k=4
        )
        examples = []
        for rec, score in neighbors[:6]:
            examples.append({
                "similarity": round(score, 3),
                "postText": rec.row.get("postText", ""),
                "comment": rec.row.get("comment", ""),
                "labels": {col: rec.row.get(col, "") for col in LABEL_COLUMNS},
                "keyword": rec.row.get("keyword", ""),
            })
        return f"""
Annotate the Facebook comment using fixed labels only.
Return compact JSON with keys: subBrandName, sentiment, category, subCategory, emotion, profileTag, keyword, confidence, reason.

Rules:
- Choose labels only from taxonomy.
- Use the post to resolve vague comments.
- If the comment names another brand, annotate that brand.
- keyword must be from the comment text, 1 to 3 words, and sentiment-explanatory. Do not use brand-only keywords.
- Generic support/follow/greeting comments should be NEUTRAL and Passive User if not skipped by rules.

Taxonomy:
{render_taxonomy(self.taxonomy)}

New item:
postText: {row.get('postText', '')}
comment: {row.get('comment', '')}

Similar examples:
{examples}

Relevant human correction notes:
{feedback_notes}
""".strip()

    # ------------------------------------------------------------------ #
    # Label helpers
    # ------------------------------------------------------------------ #

    def _validate_model_labels(
        self, labels: Dict[str, str], fallback: Dict[str, str]
    ) -> Dict[str, str]:
        out = dict(fallback)
        for col in LABEL_COLUMNS:
            value = str(labels.get(col, "")).strip()
            if value in self.taxonomy.get(col, []):
                out[col] = value
        out["keyword"] = str(labels.get("keyword", "")).strip()
        return out

    def _result_from_record(
        self, base: Dict[str, str], rec: Record, source: str, confidence: float, reason: str
    ) -> AnnotationResult:
        labels = {col: rec.row.get(col, "") for col in LABEL_COLUMNS}
        labels["keyword"] = rec.row.get("keyword", "")
        return self._result_from_labels(base, labels, source, confidence, reason, [(rec, confidence)])

    def _result_from_labels(
        self,
        base: Dict[str, str],
        labels: Dict[str, str],
        source: str,
        confidence: float,
        reason: str,
        neighbors: List[Tuple[Record, float]],
    ) -> AnnotationResult:
        out = {col: base.get(col, "") for col in OUTPUT_COLUMNS}
        labels = self._contextual_adjustments(out, labels)
        for col in LABEL_COLUMNS:
            out[col] = labels.get(col, out.get(col, ""))
        out["keyword"] = self._keyword_for_output(out, labels)
        return AnnotationResult(
            row=out,
            source=source,
            confidence=confidence,
            reason=reason,
            neighbors=[
                {
                    "score": f"{score:.3f}",
                    "id": rec.row.get("id", ""),
                    "subBrandName": rec.row.get("subBrandName", ""),
                    "sentiment": rec.row.get("sentiment", ""),
                    "category": rec.row.get("category", ""),
                    "subCategory": rec.row.get("subCategory", ""),
                }
                for rec, score in neighbors[:3]
            ],
        )

    def _skip_result(self, base: Dict[str, str]) -> Optional[AnnotationResult]:
        comment = normalize_text(base.get("comment", ""), strip_hashtags=False)
        support_cues = ("support", "follow", "ফলো", "সাপোর্ট", "সাপট", "ফলো করেন", "সাপোর্ট করেন")
        greetings = ("good morning", "good night", "শুভ সকাল", "শুভ রাত্রি", "আসসালামু", "ধন্যবাদ")
        post_context = normalize_text(base.get("postText", ""), strip_hashtags=False)
        promotion_context = any(
            cue in post_context
            for cue in ("prize", "win", "জিত", "পুরস্কার", "কনটেস্ট", "contest", "offer", "অফার")
        )
        if any(cue in comment for cue in support_cues):
            row = dict(base)
            row.update({
                "sentiment": "NEUTRAL",
                "profileTag": "Passive User",
                "emotion": "NEUTRAL",
                "keyword": self._keyword_for_output(base, {"sentiment": "NEUTRAL"}),
            })
            return AnnotationResult(
                row=row, source="skip_rule", confidence=1.0,
                reason="Skipped support/follow request.", skipped=True,
            )
        if (
            any(cue in comment for cue in greetings)
            and len(unicode_tokens(comment)) <= 4
            and not promotion_context
        ):
            row = dict(base)
            row.update({
                "sentiment": "NEUTRAL",
                "profileTag": "Passive User",
                "emotion": "NEUTRAL",
                "keyword": self._keyword_for_output(base, {"sentiment": "NEUTRAL"}),
            })
            return AnnotationResult(
                row=row, source="skip_rule", confidence=1.0,
                reason="Skipped generic greeting/social comment.", skipped=True,
            )
        return None

    def _contextual_adjustments(
        self, row: Dict[str, str], labels: Dict[str, str]
    ) -> Dict[str, str]:
        out = dict(labels)
        post = row.get("postText", "")
        comment = row.get("comment", "")
        combined_raw = f"{post} {comment}"
        explicit_comment_brand = find_brand_mentions(comment, self.taxonomy.get("subBrandName", []))
        explicit_any_brand = find_brand_mentions(combined_raw, self.taxonomy.get("subBrandName", []))
        brand = (
            explicit_comment_brand[0][0]
            if explicit_comment_brand
            else (explicit_any_brand[0][0] if explicit_any_brand else None)
        )
        if not brand:
            brand = self.web.resolve(combined_raw, self.taxonomy.get("subBrandName", []))
        if brand:
            previous = out.get("subBrandName", "")
            out["subBrandName"] = brand
            defaults = self.brand_defaults.get(brand, {})
            if defaults.get("category") and (not out.get("category") or previous != brand):
                out["category"] = defaults["category"]

        combined = normalize_text(combined_raw, strip_hashtags=False)
        c = normalize_text(comment, strip_hashtags=False)
        category_cues = (
            (("noodle", "noodles", "নুডলস", "নুডুলস"), "Noodles"),
            (("coffee", "nescafe", "কফি", "নেসক্যাফে"), "Coffee"),
            (("milk", "দুধ", "মিল্ক"), "Milk Powder"),
            (("chocolate", "kitkat", "চকলেট"), "Chocolate Bars"),
            (("cerelac", "সেরেলাক"), "Baby Food"),
        )
        category_matched = False
        for cues, category in category_cues:
            if category in self.taxonomy.get("category", []) and any(cue in combined for cue in cues):
                out["category"] = category
                category_matched = True
                break

        neg = ("did not like", "didn't like", "dont like", "don't like", "not good", "bad", "worse",
               "ভালো না", "পছন্দ না", "বাজে", "খারাপ")
        pos = ("good", "nice", "love", "delicious", "enjoy", "উপভোগ", "ভালো", "মজার", "সুন্দর",
               "দারুণ", "অভিনন্দন")
        if any(x in c for x in neg):
            out["sentiment"] = "NEGATIVE"
            out["profileTag"] = "Detractor"
            if "SADNESS" in self.taxonomy.get("emotion", []):
                out["emotion"] = "SADNESS"
        elif any(x in c for x in pos):
            out["sentiment"] = "POSITIVE"
            if "HAPPINESS" in self.taxonomy.get("emotion", []) and any(
                x in c for x in ("অভিনন্দন", "মজার", "দারুণ")
            ):
                out["emotion"] = "HAPPINESS"

        if (
            any(x in c for x in ("taste", "flavour", "flavor", "স্বাদ", "মজা", "মজার"))
            and "Taste" in self.taxonomy.get("subCategory", [])
        ):
            out["subCategory"] = "Taste"
        if (
            any(x in combined for x in ("childhood", "ছোটবেলা", "ছেলেবেলা", "since childhood"))
            and "Affinity" in self.taxonomy.get("subCategory", [])
        ):
            out["subCategory"] = "Affinity"
        if (
            any(x in combined for x in ("prize", "win", "জিত", "পুরস্কার", "কনটেস্ট", "contest"))
            and "Promotion" in self.taxonomy.get("subCategory", [])
        ):
            out["subCategory"] = "Promotion"
            if not brand:
                out["subBrandName"] = ""
            if not category_matched and "Corporate" in self.taxonomy.get("category", []):
                out["category"] = "Corporate"
            if "HAPPINESS" in self.taxonomy.get("emotion", []):
                out["emotion"] = "HAPPINESS"
        return out

    # ------------------------------------------------------------------ #
    # Keyword extraction
    # ------------------------------------------------------------------ #

    def _keyword_for_output(self, row: Dict[str, str], labels: Dict[str, str]) -> str:
        comment = row.get("comment", "")
        sentiment = (labels.get("sentiment") or row.get("sentiment") or "").upper()
        keyword = self._sentiment_keyword(comment, sentiment)
        if not keyword:
            candidate = labels.get("keyword", "") or row.get("keyword", "")
            if candidate and not self._is_brand_only(candidate):
                keyword = candidate
        if not keyword:
            keyword = self._meaningful_keyword(comment)
        else:
            keyword = self._meaningful_keyword(keyword)
        if self._is_brand_only(keyword):
            keyword = self._meaningful_keyword(comment)
        return keyword

    def _meaningful_keyword(self, text: str) -> str:
        tokens = unicode_tokens(text)
        if not tokens:
            return first_n_words(text, 3)

        filler = {
            "আমি", "আমিও", "আমার", "আমরা", "এটা", "এইটা", "এখন", "তো", "ও", "হ্যাঁ", "না",
            "আপু", "আপা", "ভাই", "ভাইয়া", "দিদি", "ম্যাম",
            "করেছেন", "করেছে", "করছেন", "করলেন", "দিয়েছেন", "হয়েছে", "হয়েছেন",
            "i", "me", "too", "also", "same", "yes", "yeah", "the", "it", "this", "that",
        }
        meaningful = {
            "ছোটবেলা", "খাই", "খাচ্ছি", "খাওয়া", "খাব", "উপভোগ", "মজার",
            "ভালো", "সুন্দর", "দারুণ", "দারুন", "অসাধারণ", "চমৎকার",
            "স্বাদ", "টেস্ট", "দাম", "পছন্দ", "খারাপ", "বাজে",
            "প্যাকেজিং", "প্যাকেজ", "মান", "কোয়ালিটি",
            "childhood", "eat", "eating", "enjoy", "taste", "good", "nice", "love", "bad", "price",
            "packaging", "quality", "amazing", "awesome", "excellent", "wonderful",
        }

        best = tokens[:3]
        best_score = -1
        max_window = min(3, len(tokens))
        for size in range(max_window, 0, -1):
            for start in range(0, len(tokens) - size + 1):
                window = tokens[start: start + size]
                lowered = [token.casefold() for token in window]
                score = 0
                score += sum(3 for token in lowered if token in meaningful)
                score -= sum(2 for token in lowered if token in filler)
                if start > 0:
                    score += 1
                if size == 3:
                    score += 1
                if score > best_score:
                    best = window
                    best_score = score
        return " ".join(best[:3])

    def _sentiment_keyword(self, comment: str, sentiment: str) -> str:
        c = normalize_text(comment, strip_hashtags=False)
        cues = {
            "NEGATIVE": ("did not like", "didn't like", "not good", "ভালো না", "পছন্দ না", "বাজে", "খারাপ"),
            "POSITIVE": ("এখন উপভোগ করছি", "so good", "very nice", "ভালো উদ্যোগ", "খুব ভালো",
                         "delicious", "উপভোগ করছি", "মজার", "ভালো", "nice", "love"),
            "NEUTRAL": ("দাম", "price", "কোথায় পাব", "কোথায়", "জানতে চাই"),
        }
        for cue in cues.get(sentiment, ()):
            if normalize_text(cue, strip_hashtags=False) in c:
                return cue
        return ""

    def _is_brand_only(self, keyword: str) -> bool:
        tokens = unicode_tokens(keyword)
        if not tokens:
            return False
        matches = find_brand_mentions(keyword, self.taxonomy.get("subBrandName", []))
        return bool(matches) and len(tokens) <= 2

    def recent_feedback(self, limit: int = 20) -> List[Dict[str, str]]:
        return list(reversed(self.feedback.items[-limit:]))

    def _brand_defaults(self) -> Dict[str, Dict[str, str]]:
        counters: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        for row in self.rows:
            brand = row.get("subBrandName", "")
            if not brand:
                continue
            for col in ("category", "subCategory", "emotion", "profileTag"):
                value = row.get(col, "")
                if value:
                    counters[brand][col][value] += 1
        return {
            brand: {col: counts.most_common(1)[0][0] for col, counts in by_col.items()}
            for brand, by_col in counters.items()
        }
