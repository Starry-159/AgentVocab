#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from agentvocab.io import get_logger, load_json
from agentvocab.reachability import load_reachability_texts, normalize_scored_tokens, select_reachable_tokens


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter mined tokens by real tokenizer reachability.")
    parser.add_argument("--scored-tokens", required=True, help="Scored candidate-token JSON file.")
    parser.add_argument("--corpus", required=True, help="JSONL corpus with actual_input text.")
    parser.add_argument("--tokenizer", required=True, help="Base tokenizer path.")
    parser.add_argument("--output-dir", required=True, help="Directory for top-N token lists.")
    parser.add_argument("--token-type", required=True, help="Name used in output filenames, e.g. structural or content.")
    parser.add_argument("--targets", type=int, nargs="+", default=None, help="Target token counts.")
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Optional prefix for output filenames. If set, filenames use the actual selected count.",
    )
    parser.add_argument("--text-field", default="actual_input")
    parser.add_argument("--pool-multiplier", type=int, default=3)
    parser.add_argument("--min-hit-ratio", type=float, default=0.001)
    parser.add_argument("--sample-size", type=int, default=None, help="Optional number of corpus records to sample.")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed used when --sample-size is set.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.targets:
        raise ValueError("Specify --targets. Use --targets -1 to check all candidates.")
    if args.targets and -1 in args.targets and len(args.targets) > 1:
        raise ValueError("Use --targets -1 by itself when selecting all candidates.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = args.targets
    pool_multiplier = args.pool_multiplier
    if targets == [-1]:
        candidate_count = len(normalize_scored_tokens(load_json(args.scored_tokens)))
        targets = [candidate_count]
        pool_multiplier = 1
        LOGGER.info("Using all %d candidates for reachability filtering", candidate_count)

    LOGGER.info("Starting reachability filtering for targets: %s", ", ".join(map(str, targets)))
    shared_texts = None
    if args.sample_size is not None and args.sample_size > 0:
        LOGGER.info("Preparing shared sampled corpus for all targets")
        shared_texts = load_reachability_texts(
            args.corpus,
            text_field=args.text_field,
            sample_size=args.sample_size,
            random_seed=args.random_seed,
        )

    for target in targets:
        temporary_output_file = output_dir / f".tmp_reachable_{args.token_type}_{target}.json"
        selected = select_reachable_tokens(
            args.scored_tokens,
            args.corpus,
            args.tokenizer,
            temporary_output_file,
            target_number=target,
            text_field=args.text_field,
            pool_multiplier=pool_multiplier,
            min_hit_ratio=args.min_hit_ratio,
            sample_size=args.sample_size,
            random_seed=args.random_seed,
            texts=shared_texts,
        )
        if args.output_prefix:
            output_file = output_dir / f"{args.output_prefix}_{len(selected)}_tokens.json"
        else:
            output_file = output_dir / f"top_{len(selected)}_reachable_{args.token_type}_tokens.json"
        temporary_output_file.replace(output_file)
        LOGGER.info("Target %d: selected %d tokens -> %s", target, len(selected), output_file)


if __name__ == "__main__":
    main()
