"""Convert news-tls (T17 / Crisis / ENTITIES) topic folders into unified chronological JSONL streams."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from revitls.news_tls import convert_dataset_root, convert_news_tls_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TLS corpora into chronological streams.")
    parser.add_argument("--source", type=Path, required=True, help="Dataset dir or single topic dir")
    parser.add_argument("--output", type=Path, required=True, help="Output dir or JSONL file")
    args = parser.parse_args()

    if any(
        (args.source / name).exists()
        for name in ("articles.preprocessed.jsonl.gz", "articles.jsonl.gz", "articles.jsonl")
    ):
        n = convert_news_tls_topic(args.source, args.output)
        print(f"Wrote {n} articles -> {args.output}")
    else:
        stats = convert_dataset_root(args.source, args.output)
        for topic, n in stats.items():
            print(f"  {topic}: {n} articles")


if __name__ == "__main__":
    main()
