import argparse
from importlib import metadata
import json
from pathlib import Path
import sys
import unicodedata

from .data import download, read_rows, summarize
from .experiment import compare, tune
from .ranking import Index, Recipe, tokens


def _format_query(query: str, max_len: int = 120) -> str:
    """Format query text safely for single-line human-readable terminal output."""
    parts = []
    for ch in query:
        code = ord(ch)
        if ch == "\\":
            parts.append("\\\\")
        elif ch == '"':
            parts.append('\\"')
        elif ch == "\n":
            parts.append("\\n")
        elif ch == "\r":
            parts.append("\\r")
        elif ch == "\t":
            parts.append("\\t")
        elif not ch.isprintable() or unicodedata.category(ch).startswith("C"):
            parts.append(f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}")
        else:
            parts.append(ch)
    text = "".join(parts)
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return f'"{text}"'


def _load_search_results(folder: Path, out: Path, query: str) -> tuple[dict, list[str]]:
    if (out / "history.json").exists():
        from .formulas import CHOICES, compile_score

        best = json.loads((out / "history.json").read_text(encoding="utf-8"))["best"]
        recipe = compile_score(tuple(best[field] for field in CHOICES))
    else:
        recipe = Recipe(**json.loads((out / "recipe.json").read_text(encoding="utf-8")))
    docs = read_rows(folder / "corpus.jsonl")
    index = Index(docs)
    return docs, index.top(index.prepare(query), recipe)


def _print_dataset_summary(folder: Path, stream=None) -> None:
    """One scannable line so a new user can confirm which dataset loaded.

    Goes to stderr when stdout must stay machine readable (--jsonl).
    A broken dataset is left to the command's own, clearer error.
    """
    try:
        counts = summarize(folder)
    except (OSError, ValueError):
        return
    print(
        f"dataset: {counts['documents']} documents, {counts['queries']} queries, "
        f"{counts['train_qrels']} train qrels, {counts['test_qrels']} test qrels",
        file=stream or sys.stdout,
    )


def _search_jsonl(folder: Path, out: Path, query: str) -> None:
    docs, matches = _load_search_results(folder, out, query)
    for rank, key in enumerate(matches, 1):
        doc = docs[key]
        record = {
            "rank": rank,
            "id": key,
            "title": doc.get("title") or doc["text"][:120],
        }
        print(json.dumps(record, ensure_ascii=False))


def _search_text(folder: Path, out: Path, query: str) -> None:
    docs, matches = _load_search_results(folder, out, query)
    if not matches:
        label = "document" if len(docs) == 1 else "documents"
        if not query.strip():
            print(f"No matching documents: query is empty (searched {len(docs)} {label}).")
        elif not tokens(query):
            print(
                f"No matching documents for query {_format_query(query)}: "
                f"query has no searchable terms (searched {len(docs)} {label})."
            )
        else:
            print(
                f"No matching documents for query {_format_query(query)} "
                f"(searched {len(docs)} {label})."
            )
        return
    for key in matches:
        doc = docs[key]
        print(key, doc.get("title") or doc["text"][:120], sep="\t")


def _render_redacted_report(out: Path) -> None:
    from .report import render

    state_path = out / "history.json" if (out / "history.json").exists() else out / "run.json"
    run = json.loads(state_path.read_text(encoding="utf-8"))
    test_data = json.loads((out / "test.json").read_text(encoding="utf-8"))
    render(out, run, test_data["summary"], test_data["results"], {}, redact_queries=True)


def main():
    parser = argparse.ArgumentParser(
        description="Tune a lexical ranker on local relevance judgments."
    )
    try:
        version = metadata.version("rankmill")
    except metadata.PackageNotFoundError:
        version = "unknown"
    parser.add_argument(
        "--version", action="version", version=f"rankmill {version}",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download SciFact from BEIR")
    fetch.add_argument("data", type=Path, nargs="?", default=Path("scifact"))
    night = commands.add_parser(
        "overnight", help="evolve scoring functions, export the winner and test it"
    )
    night.add_argument("data", type=Path)
    night.add_argument("--out", type=Path, default=Path("runs/night"))
    night.add_argument(
        "--hours", type=float, default=8, help="search time per invocation"
    )
    night.add_argument(
        "--trials", type=int, help="cap total trials, including previous runs"
    )
    night.add_argument("--seed", type=int, default=42)
    night.add_argument(
        "--low-memory", action="store_true",
        help="bound the training-query feature cache; can slow down each trial",
    )
    night.add_argument(
        "--redact-queries", action="store_true",
        help="replace query text and IDs with opaque row numbers in report.html",
    )
    for command, help_text in [
        ("tune", "optimize training nDCG@10"),
        ("test", "compare on held-out queries"),
        ("search", "run the selected recipe"),
    ]:
        p = commands.add_parser(command, help=help_text)
        p.add_argument("data", type=Path)
        p.add_argument("--out", type=Path, default=Path("runs/default"))
        if command == "tune":
            p.add_argument("--trials", type=int, default=32)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument(
                "--min-baseline-recall", action="store_true",
                help="only select recipes with training recall at least BM25's",
            )
        if command == "test":
            p.add_argument(
                "--redact-queries", action="store_true",
                help="replace query text and IDs with opaque row numbers in report.html",
            )
        if command == "search":
            p.add_argument("query")
            p.add_argument(
                "--jsonl",
                action="store_true",
                help="emit one JSON object per result with rank, id, and title",
            )
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            download(args.data)
        elif args.command == "overnight":
            from .night import overnight

            overnight(
                args.data, args.out, args.hours, args.trials, args.seed,
                low_memory=args.low_memory,
            )
            if args.redact_queries:
                _render_redacted_report(args.out)
        elif args.command == "tune":
            _print_dataset_summary(args.data, stream=sys.stderr)
            if args.min_baseline_recall:
                from .recall_tune import tune_recall

                tune_recall(args.data, args.out, args.trials, args.seed)
            else:
                tune(args.data, args.out, args.trials, args.seed)
        elif args.command == "test":
            from .recall_tune import compare_recall_if_used

            if not compare_recall_if_used(args.data, args.out):
                compare(args.data, args.out)
            if args.redact_queries:
                _render_redacted_report(args.out)
        else:
            _print_dataset_summary(args.data, stream=sys.stderr)
            if args.jsonl:
                _search_jsonl(args.data, args.out, args.query)
            else:
                _search_text(args.data, args.out, args.query)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
