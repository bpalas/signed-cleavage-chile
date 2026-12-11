"""
CLI del swarm optimizer.

Uso:
    python -m signed_cleavage.swarm
    python -m signed_cleavage.swarm --iterations 40 --budget 4.0
    python -m signed_cleavage.swarm --splits-only
"""
from __future__ import annotations
import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Swarm optimizer — loop RL para extracción política"
    )
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--budget", type=float, default=8.0, help="Presupuesto en USD")
    parser.add_argument("--target", type=float, default=0.85, help="Score objetivo")
    parser.add_argument(
        "--splits-only", action="store_true", help="Solo genera splits.json y sale"
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: Variable de entorno GEMINI_API_KEY no definida.")
        print("  Seteala con: $env:GEMINI_API_KEY = 'tu-key'")
        sys.exit(1)

    from signed_cleavage.swarm.splits import load_splits
    splits = load_splits()
    print(
        f"Splits: eval={len(splits['eval'])} artículos, "
        f"test={len(splits['test'])} artículos"
    )

    if args.splits_only:
        print("Splits guardados.")
        return

    from signed_cleavage.swarm.loop import run_loop
    run_loop(
        max_iter=args.iterations,
        budget_usd=args.budget,
        target_score=args.target,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
