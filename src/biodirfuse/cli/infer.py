"""Command-line inference over a trained BioDirFuse checkpoint."""
from __future__ import annotations

import argparse
import json
import sys

from biodirfuse.case_study.inference import CaseStudyPredictor


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BioDirFuse case-study inference")
    p.add_argument("--config", required=True, help="Path to the YAML config for the dataset/model")
    p.add_argument("--checkpoint", default=None, help="Path to a .pt checkpoint (random init if omitted)")
    p.add_argument("--entity", required=True, help="Query head entity (name or id)")
    p.add_argument("--relation", required=True, help="Query relation (name or numeric id)")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hide-known-positives", action="store_true",
                   help="Exclude training-graph links from the ranking")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of a table")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        predictor = CaseStudyPredictor.from_artifacts(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=args.device,
            require_checkpoint=False,
        )
    except FileNotFoundError as exc:
        sys.exit(f"Config or checkpoint not found: {exc}\n"
                 f"Real dataset configs are not shipped; copy configs/template.yaml and edit it.")
    try:
        preds = predictor.predict(
            entity=args.entity,
            relation=args.relation,
            top_k=args.top_k,
            hide_known_positives=args.hide_known_positives,
        )
    except ValueError as exc:
        sys.exit(f"Invalid query: {exc}")
    rows = [
        {
            "rank": p.rank,
            "candidate": p.entity,
            "name": p.entity_name,
            "score": round(float(p.score), 6),
        }
        for p in preds
    ]
    if args.json:
        print(json.dumps(rows))
    else:
        print(f"{'rank':>4}  {'candidate':<24} {'score':>10}  name")
        for r in rows:
            print(f"{r['rank']:>4}  {r['candidate']:<24} {r['score']:>10}  {r['name'] or ''}")


if __name__ == "__main__":
    main()
