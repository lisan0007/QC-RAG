import csv
import json
import os
import tempfile
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

from .brands import canonical_brands
from .schema import LABEL_COLUMNS, OUTPUT_COLUMNS, Record
from .text import normalize_text, pair_text, remove_hashtags

CANONICAL_FIXES = {
    "subCategory": {"Promotions": "Promotion", "Promotional": "Promotion"},
    "emotion": {"CURIOSITY": "CURIOUS", "": "NEUTRAL"},
}


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def learned_csv_path(reference_path: str) -> str:
    """Return the path of the sidecar learned-rows CSV."""
    directory = os.path.dirname(os.path.abspath(reference_path))
    return os.path.join(directory, "QC-RAG-Learned.csv")


def learned_jsonl_path(reference_path: str) -> str:
    """Return the path of the fast-append JSONL sidecar."""
    directory = os.path.dirname(os.path.abspath(reference_path))
    return os.path.join(directory, "QC-RAG-Learned.jsonl")


# ---------------------------------------------------------------------------
# Core normalisation
# ---------------------------------------------------------------------------

def canonical_value(column: str, value: str) -> str:
    value = (value or "").strip()
    return CANONICAL_FIXES.get(column, {}).get(value, value)


def normalize_row(row: Dict[str, str]) -> Dict[str, str]:
    out = {col: (row.get(col, "") or "").strip() for col in OUTPUT_COLUMNS}
    out["postText"] = remove_hashtags(out["postText"])
    for col in LABEL_COLUMNS:
        out[col] = canonical_value(col, out.get(col, ""))
    return out


# ---------------------------------------------------------------------------
# CSV read / write
# ---------------------------------------------------------------------------

def read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return [normalize_row(row) for row in csv.DictReader(handle)]


def write_csv_atomic(path: str, rows: Iterable[Dict[str, str]]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="qc-rag-", suffix=".csv", dir=directory)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def append_or_replace(path: str, new_row: Dict[str, str]) -> bool:
    """Legacy helper kept for compatibility — writes to the given path directly."""
    rows = read_csv(path)
    new_row = normalize_row(new_row)
    replaced = False
    for i, row in enumerate(rows):
        same_id = new_row.get("id") and row.get("id") == new_row.get("id")
        same_pair = (
            row.get("postText") == new_row.get("postText")
            and row.get("comment") == new_row.get("comment")
        )
        if same_id or same_pair:
            rows[i] = new_row
            replaced = True
            break
    if not replaced:
        rows.append(new_row)
    write_csv_atomic(path, rows)
    return not replaced


# ---------------------------------------------------------------------------
# Sidecar learned-file helpers
# ---------------------------------------------------------------------------

def fast_append_learned(reference_path: str, row: Dict[str, str]) -> None:
    """
    Append a single normalised row to the fast JSONL sidecar.

    This is an O(1) write — no CSV re-read needed.
    """
    path = learned_jsonl_path(reference_path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    row = normalize_row(row)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_learned(reference_path: str) -> List[Dict[str, str]]:
    """
    Load all learned rows from both the CSV sidecar and the JSONL sidecar,
    merging them (JSONL rows are newer and take precedence on duplicate pair).
    """
    rows_csv = read_csv(learned_csv_path(reference_path))

    rows_jsonl: List[Dict[str, str]] = []
    jsonl_path = learned_jsonl_path(reference_path)
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows_jsonl.append(normalize_row(json.loads(line)))
                except Exception:
                    continue

    # Merge: CSV first, then JSONL rows override by (postText, comment) pair
    seen: Dict[Tuple[str, str], int] = {}
    merged: List[Dict[str, str]] = []
    for row in rows_csv + rows_jsonl:
        key = (row.get("postText", ""), row.get("comment", ""))
        if key in seen:
            merged[seen[key]] = row  # update in-place
        else:
            seen[key] = len(merged)
            merged.append(row)
    return merged


def replace_in_learned(reference_path: str, new_row: Dict[str, str]) -> None:
    """
    Update an existing row (by id or pair) in the learned CSV and clear
    any matching JSONL entries by rewriting from scratch.
    """
    new_row = normalize_row(new_row)
    existing = load_learned(reference_path)

    replaced = False
    for i, row in enumerate(existing):
        same_id = new_row.get("id") and row.get("id") == new_row.get("id")
        same_pair = (
            row.get("postText") == new_row.get("postText")
            and row.get("comment") == new_row.get("comment")
        )
        if same_id or same_pair:
            existing[i] = new_row
            replaced = True
            break
    if not replaced:
        existing.append(new_row)

    # Write back to CSV and clear JSONL (compact)
    write_csv_atomic(learned_csv_path(reference_path), existing)
    jsonl_path = learned_jsonl_path(reference_path)
    if os.path.exists(jsonl_path):
        os.unlink(jsonl_path)


def compact_learned(reference_path: str) -> int:
    """
    Deduplicate and flush all pending JSONL rows into the learned CSV.
    Returns the number of unique learned rows after compaction.
    """
    rows = load_learned(reference_path)
    write_csv_atomic(learned_csv_path(reference_path), rows)
    jsonl_path = learned_jsonl_path(reference_path)
    if os.path.exists(jsonl_path):
        os.unlink(jsonl_path)
    return len(rows)


def count_learned(reference_path: str) -> int:
    """Return a fast approximate count of learned rows (CSV + JSONL lines)."""
    n = 0
    csv_p = learned_csv_path(reference_path)
    if os.path.exists(csv_p):
        with open(csv_p, encoding="utf-8-sig") as fh:
            n += max(0, sum(1 for _ in fh) - 1)  # subtract header
    jsonl_p = learned_jsonl_path(reference_path)
    if os.path.exists(jsonl_p):
        with open(jsonl_p, encoding="utf-8") as fh:
            n += sum(1 for line in fh if line.strip())
    return n


# ---------------------------------------------------------------------------
# Record / taxonomy builders
# ---------------------------------------------------------------------------

def build_records(rows: Iterable[Dict[str, str]]) -> List[Record]:
    records: List[Record] = []
    for row in rows:
        post = row.get("postText", "")
        comment = row.get("comment", "")
        records.append(
            Record(
                row=row,
                normalized_post=normalize_text(post),
                normalized_comment=normalize_text(comment),
                normalized_pair=normalize_text(pair_text(post, comment)),
            )
        )
    return records


def build_taxonomy(rows: Iterable[Dict[str, str]]) -> Dict[str, List[str]]:
    values = defaultdict(Counter)
    for row in rows:
        for col in LABEL_COLUMNS:
            value = canonical_value(col, row.get(col, ""))
            if value:
                values[col][value] += 1
    taxonomy = {
        col: [item for item, _ in counts.most_common()]
        for col, counts in values.items()
    }
    taxonomy["subBrandName"] = canonical_brands(taxonomy.get("subBrandName", []))
    taxonomy.setdefault("sentiment", ["POSITIVE", "NEUTRAL", "NEGATIVE"])
    taxonomy.setdefault("profileTag", ["Passive User", "Promoter", "Detractor"])
    taxonomy.setdefault(
        "emotion",
        ["NEUTRAL", "HAPPINESS", "LOVE", "CURIOUS", "SADNESS", "ANGER", "SARCASM"],
    )
    return taxonomy
