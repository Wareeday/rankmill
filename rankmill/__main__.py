import argparse
from dataclasses import fields
from importlib import metadata
import json
import math
from pathlib import Path
import sys
import unicodedata

from .data import check_input_unicode, download, read_rows
from .experiment import compare, tune
from .formulas import CHOICES, compile_score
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
        budget = max(0, max_len - 3)
        kept = []
        length = 0
        for part in parts:
            if length + len(part) > budget:
                break
            kept.append(part)
            length += len(part)
        text = "".join(kept) + "..."
    return f'"{text}"'


_MAX_HOURS = 8760.0
_MAX_TRIALS = 1_000_000


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_hours(value: str) -> float:
    if "_" in value:
        raise argparse.ArgumentTypeError("must be a positive number without underscores")
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be a positive number up to {_MAX_HOURS:g}"
        ) from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    if number > _MAX_HOURS:
        raise argparse.ArgumentTypeError(f"must be at most {_MAX_HOURS:g} hours")
    return number


def _positive_trials(value: str) -> int:
    if "_" in value:
        raise argparse.ArgumentTypeError(
            "must be a positive integer without underscores"
        )
    if not value or not value.isascii() or not value.isdigit():
        raise argparse.ArgumentTypeError(
            f"must be a positive integer between 1 and {_MAX_TRIALS}"
        )
    stripped = value.lstrip("0")
    if not stripped:
        raise argparse.ArgumentTypeError(
            f"must be a positive integer between 1 and {_MAX_TRIALS}"
        )
    if len(stripped) > len(str(_MAX_TRIALS)) or int(stripped) > _MAX_TRIALS:
        raise argparse.ArgumentTypeError(f"must be at most {_MAX_TRIALS}")
    return int(stripped)


def _load_history_best(history_path: Path) -> dict:
    """Read and validate the best genome in a history.json."""
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid history file {history_path}: {error.msg} "
            f"(line {error.lineno}, column {error.colno})"
        ) from None
    if not isinstance(data, dict):
        raise ValueError(
            f"invalid history file {history_path}: expected a JSON object, "
            f"got {type(data).__name__}"
        )
    best = data.get("best")
    if not isinstance(best, dict):
        raise ValueError(
            f"invalid history file {history_path}: expected a 'best' object, "
            f"got {type(best).__name__}"
        )

    required = set(CHOICES)
    supplied = set(best)
    unknown = sorted(supplied - required)
    missing = sorted(required - supplied)
    problems = []
    if unknown:
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    if missing:
        problems.append(f"missing required field(s): {', '.join(missing)}")
    if problems:
        raise ValueError(f"invalid history file {history_path}: {'; '.join(problems)}")

    try:
        Recipe(**{name: best[name] for name in ("k1", "b", "title", "rarity", "coverage")})
        for name in ("frequency", "weight", "pool"):
            if best[name] not in CHOICES[name]:
                raise ValueError(
                    f"recipe {name} must be one of {', '.join(CHOICES[name])}, "
                    f"got {best[name]!r}"
                )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid history file {history_path}: {error}") from None
    return best


def _load_search_index(folder: Path, out: Path) -> tuple[dict, Index, object]:
    history_path = out / "history.json"
    recipe_path = out / "recipe.json"
    if history_path.exists():
        if recipe_path.exists():
            raise ValueError(f"{out} contains both history.json and recipe.json. "
                             "Use --out to select a directory with only the intended result.")
        best = _load_history_best(history_path)
        recipe = compile_score(tuple(best[field] for field in CHOICES))
    elif recipe_path.exists():
        try:
            recipe_data = json.loads(recipe_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid recipe file {recipe_path}: {error.msg} "
                f"(line {error.lineno}, column {error.colno})"
            ) from None
        if not isinstance(recipe_data, dict):
            raise ValueError(
                f"invalid recipe file {recipe_path}: expected a JSON object, "
                f"got {type(recipe_data).__name__}"
            )

        required = {field.name for field in fields(Recipe)}
        supplied = set(recipe_data)
        unknown = sorted(supplied - required)
        missing = sorted(required - supplied)
        problems = []
        if unknown:
            problems.append(f"unknown field(s): {', '.join(unknown)}")
        if missing:
            problems.append(f"missing required field(s): {', '.join(missing)}")
        if problems:
            raise ValueError(f"invalid recipe file {recipe_path}: {'; '.join(problems)}")

        try:
            recipe = Recipe(**recipe_data)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid recipe file {recipe_path}: {error}") from None
    else:
        raise ValueError(f"no tuned recipe in {out}. Run rankmill tune or rankmill overnight "
                         "first, or check --out.")
    docs = read_rows(folder / "corpus.jsonl")
    return docs, Index(docs), recipe


def _load_search_results(
    folder: Path, out: Path, query: str, limit: int = 10
) -> tuple[dict, list[str]]:
    docs, index, recipe = _load_search_index(folder, out)
    return docs, index.top(index.prepare(query), recipe, k=limit)


def _no_match_message(docs: dict, query: str) -> str:
    label = "document" if len(docs) == 1 else "documents"
    if not query.strip():
        return f"No matching documents: query is empty (searched {len(docs)} {label})."
    if not tokens(query):
        return (
            f"No matching documents for query {_format_query(query)}: "
            f"query has no searchable terms (searched {len(docs)} {label})."
        )
    return (
        f"No matching documents for query {_format_query(query)} "
        f"(searched {len(docs)} {label})."
    )


def _read_batch_queries(queries_file: Path) -> list[str]:
    text = queries_file.read_text(encoding="utf-8-sig")
    queries = [line.strip() for line in text.splitlines() if line.strip()]
    if not queries:
        raise ValueError(f"no queries found in {queries_file}")
    return queries


def _search_batch(
    folder: Path, out: Path, queries_file: Path, limit: int = 10, *, as_jsonl: bool = False
) -> None:
    queries = _read_batch_queries(queries_file)
    docs, index, recipe = _load_search_index(folder, out)
    for idx, query in enumerate(queries):
        matches = index.top(index.prepare(query), recipe, k=limit)
        if as_jsonl:
            results = [
                {
                    "rank": rank,
                    "id": key,
                    "title": docs[key].get("title") or docs[key]["text"][:120],
                }
                for rank, key in enumerate(matches, 1)
            ]
            print(json.dumps({"query": query, "results": results}, ensure_ascii=False))
            continue
        if idx > 0:
            print()
        print(f"Query: {_format_query(query)}")
        if not matches:
            print(_no_match_message(docs, query))
            continue
        for key in matches:
            doc = docs[key]
            title = doc.get("title") or doc["text"][:120]
            print(key.translate(_TEXT_FIELD_ESCAPES), title.translate(_TEXT_FIELD_ESCAPES), sep="\t")


def _search_jsonl(folder: Path, out: Path, query: str, limit: int = 10) -> None:
    docs, matches = _load_search_results(folder, out, query, limit)
    if not matches:
        # Keep stdout valid JSONL.
        print(_no_match_message(docs, query), file=sys.stderr)
    for rank, key in enumerate(matches, 1):
        doc = docs[key]
        record = {
            "rank": rank,
            "id": key,
            "title": doc.get("title") or doc["text"][:120],
        }
        print(json.dumps(record, ensure_ascii=False))


# Escape field delimiters and every line boundary recognized by str.splitlines().
_TEXT_FIELD_ESCAPES = {ord(ch): ascii(ch)[1:-1] for ch in "\t\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"}


def _search_text(folder: Path, out: Path, query: str, limit: int = 10) -> None:
    docs, matches = _load_search_results(folder, out, query, limit)
    if not matches:
        print(_no_match_message(docs, query))
        return
    for key in matches:
        doc = docs[key]
        title = doc.get("title") or doc["text"][:120]
        print(key.translate(_TEXT_FIELD_ESCAPES), title.translate(_TEXT_FIELD_ESCAPES), sep="\t")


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
        "--hours", type=_positive_hours, default=8, help="search time per invocation"
    )
    night.add_argument(
        "--trials", type=_positive_trials, help="cap total trials, including previous runs"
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
    progress = commands.add_parser("progress", help="read an overnight progress snapshot")
    progress.add_argument("--out", type=Path, default=Path("runs/night"))
    for command, help_text in [
        ("tune", "optimize training nDCG@10"),
        ("test", "compare on held-out queries"),
        ("search", "run the selected recipe"),
    ]:
        p = commands.add_parser(command, help=help_text)
        p.add_argument("data", type=Path)
        p.add_argument("--out", type=Path, default=Path("runs/default"))
        if command == "tune":
            p.add_argument("--trials", type=_positive_trials, default=32)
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
            p.add_argument("query", nargs="?")
            p.add_argument(
                "--queries-file",
                type=Path,
                help="path to a newline-delimited file of queries to search in batch",
            )
            p.add_argument(
                "--jsonl",
                action="store_true",
                help="emit one JSON object per result (or per query with --queries-file)",
            )
            p.add_argument(
                "--limit", type=_positive_int, default=10,
                help="print at most this many results (default: 10)",
            )
    cmp_cmd = commands.add_parser(
        "compare",
        help="paired offline comparison of two saved test.json runs",
    )
    cmp_cmd.add_argument("first", type=Path, help="baseline run test.json")
    cmp_cmd.add_argument("second", type=Path, help="candidate run test.json")
    val_cmd = commands.add_parser(
        "validate",
        help="check documents, queries, and qrels and report all problems",
    )
    val_cmd.add_argument("data", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            download(args.data)
        elif args.command == "overnight":
            from .night import overnight
            from .split_check import check_split

            check_split(args.data)
            overnight(
                args.data, args.out, args.hours, args.trials, args.seed,
                low_memory=args.low_memory,
                redact_queries=args.redact_queries,
            )
        elif args.command == "progress":
            snapshot = args.out / "progress.json"
            try:
                data = json.loads(snapshot.read_text(encoding="utf-8"))
            except FileNotFoundError:
                raise ValueError(f"no overnight progress snapshot at {snapshot}") from None
            print(json.dumps(data, indent=2))
        elif args.command == "tune":
            from .size_check import warn_if_small
            from .split_check import check_split
            from .tune_lock import tune_lock

            check_split(args.data)
            # check_split may return without reading JSONL when test qrels are absent.
            # Validate before the lock can create files in --out.
            check_input_unicode(args.data)
            warn_if_small(args.data, args.trials)
            # Keep the scoring modules byte-identical so old runs can resume.
            with tune_lock(args.out):
                if args.min_baseline_recall:
                    from .recall_tune import tune_recall

                    tune_recall(args.data, args.out, args.trials, args.seed)
                else:
                    tune(args.data, args.out, args.trials, args.seed)
        elif args.command == "test":
            from .recall_tune import compare_recall_if_used

            # Report malformed rows even if the dataset fingerprint has changed.
            check_input_unicode(args.data)
            if not compare_recall_if_used(
                args.data, args.out, redact_queries=args.redact_queries
            ):
                compare(args.data, args.out, redact_queries=args.redact_queries)
        elif args.command == "compare":
            from .compare_runs import compare_test_runs

            print(json.dumps(compare_test_runs(args.first, args.second), indent=2))
        elif args.command == "validate":
            from .validate import validate_dataset

            problems, stats = validate_dataset(args.data)
            if problems:
                for problem in problems:
                    print(problem, file=sys.stderr)
                sys.exit(1)
            print(
                f"Valid dataset {args.data}: {stats['documents']} documents, "
                f"{stats['queries']} queries, {stats['train_judgments']} train / "
                f"{stats['test_judgments']} test positive judgments."
            )
        else:
            if args.queries_file is not None and args.query is not None:
                raise ValueError("pass either a single query or --queries-file, not both")
            if args.queries_file is not None:
                _search_batch(args.data, args.out, args.queries_file, args.limit, as_jsonl=args.jsonl)
            elif args.query is not None:
                if args.jsonl:
                    _search_jsonl(args.data, args.out, args.query, args.limit)
                else:
                    _search_text(args.data, args.out, args.query, args.limit)
            else:
                raise ValueError("search requires a query or --queries-file")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
