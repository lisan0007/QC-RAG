import argparse
import csv
import json

from .annotator import LearningAnnotator
from .schema import OUTPUT_COLUMNS
from .storage import read_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate CSV with QC-RAG.")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()

    annotator = LearningAnnotator(args.reference, dry_run=args.dry_run)
    rows = read_csv(args.input)
    if args.limit:
        rows = rows[: args.limit]
    out = []
    for row in rows:
        result = annotator.annotate(row.get("postText", ""), row.get("comment", ""), row.get("id", ""), learn=not args.dry_run)
        out.append(result.row)
        if args.trace:
            print(json.dumps({"id": result.row.get("id"), "source": result.source, "confidence": result.confidence, "learned": result.learned}, ensure_ascii=False))
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(out)
    print(f"Wrote {len(out)} rows to {args.output}")


if __name__ == "__main__":
    main()
