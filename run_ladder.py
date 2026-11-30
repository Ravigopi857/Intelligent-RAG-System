r"""
Ladder benchmark runner for Advanced-RAG-Gemini.

Evaluates the 6 RAG configurations against the golden dataset and generates
comparative tables and metrics under experiments/.

Usage:
    # Run smoke test on 2 questions for baseline only:
    .\.venv\Scripts\python.exe run_ladder.py --config baseline --limit 2

    # Run full benchmark on all 6 configurations:
    .\.venv\Scripts\python.exe run_ladder.py --config all
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import LADDER, Config
from src.evaluator import load_golden_dataset, run_configuration_evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_ladder")

EXPERIMENTS_DIR = Path("experiments")


def get_config_by_name(name: str) -> Optional[Config]:
    """Find Config instance by name matching."""
    norm = name.strip().lower()
    for cfg in LADDER:
        if cfg.name.lower() == norm or cfg.name.lower().replace("+", "plus_") == norm:
            return cfg
    return None


def run_benchmark(
    configs: List[Config],
    limit: Optional[int] = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Run benchmark across selected configurations and save combined results."""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    df_golden = load_golden_dataset()
    if limit is not None and limit > 0:
        df_golden = df_golden.head(limit)

    results: List[Dict] = []
    combined_file_json = EXPERIMENTS_DIR / "ladder_results.json"
    combined_file_csv = EXPERIMENTS_DIR / "ladder_results.csv"

    # Load existing results if resuming
    existing_results: Dict[str, Dict] = {}
    if resume and combined_file_json.exists():
        try:
            cached_list = json.loads(combined_file_json.read_text(encoding="utf-8"))
            for entry in cached_list:
                existing_results[entry["config"]] = entry
        except Exception:
            existing_results = {}

    print("\n" + "=" * 70)
    print("  Advanced-RAG-Gemini — Evaluation Ladder Benchmark")
    print("=" * 70)
    print(f"  Total Questions: {len(df_golden)}")
    print(f"  Target Configurations ({len(configs)}): {[c.name for c in configs]}")
    print("=" * 70 + "\n")

    for cfg in configs:
        if resume and cfg.name in existing_results and limit is None:
            print(f"  [CACHE] Config '{cfg.name}' already evaluated. Loading cached metrics.")
            results.append(existing_results[cfg.name])
            continue

        print(f"  ▶ Running evaluation for: {cfg.name} ...")
        summary = run_configuration_evaluation(
            config=cfg,
            df=df_golden,
            limit=limit,
            save_output=True,
            experiments_dir=EXPERIMENTS_DIR,
        )
        results.append(summary)

    # Format into DataFrame
    summary_df = pd.DataFrame(results)
    preferred_cols = [
        "config",
        "hit_rate",
        "recall",
        "mrr",
        "ndcg",
        "complete",
        "context_precision",
        "context_recall",
        "refusal_accuracy",
        "avg_seconds_per_query",
        "total_seconds",
    ]
    cols = [c for c in preferred_cols if c in summary_df.columns]
    summary_df = summary_df[cols]

    # Save combined outputs
    combined_file_csv.write_text(summary_df.to_csv(index=False), encoding="utf-8")
    combined_file_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("  Benchmark Summary Leaderboard")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)
    print(f"\n  ✓ Results saved to:")
    print(f"    • {combined_file_csv}")
    print(f"    • {combined_file_json}\n")

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Advanced RAG Ladder Benchmark Runner")
    parser.add_argument(
        "--config",
        type=str,
        default="all",
        help="Configuration to run ('all' or specific name: 'baseline', '+hybrid', etc.)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of questions for a quick smoke test (e.g. --limit 2)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not reuse cached results; re-run all specified configurations.",
    )

    args = parser.parse_args()

    if args.config.lower() == "all":
        target_configs = list(LADDER)
    else:
        target = get_config_by_name(args.config)
        if not target:
            print(f"Error: Unknown configuration '{args.config}'. Available: {[c.name for c in LADDER]}")
            sys.exit(1)
        target_configs = [target]

    run_benchmark(
        configs=target_configs,
        limit=args.limit,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()

