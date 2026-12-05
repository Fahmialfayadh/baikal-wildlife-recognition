"""CLI for long materialization runs: calibration, resume, and dry runs."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict

from src.preprocess.materialize import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.preprocess.cli",
        description="Materialize Stage 0 manifest rows into image shards.",
    )
    parser.add_argument("--config", required=True, help="Path to the preprocessing YAML config.")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip shards that are already complete (default: enabled).",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild every shard from scratch.")
    parser.add_argument("--limit", type=int, default=None, help="Process a deterministic subset.")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=None,
        help="Restrict processing to specific splits.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report counts without touching pixels.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    result = run(
        args.config,
        resume=args.resume,
        force=args.force,
        limit=args.limit,
        splits=args.splits,
        dry_run=args.dry_run,
    )
    print(json.dumps(asdict(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
