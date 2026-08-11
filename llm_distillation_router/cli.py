"""Command line entry point.

    python -m llm_distillation_router.cli prepare-data
    python -m llm_distillation_router.cli evaluate
    python -m llm_distillation_router.cli route "my laptop won't connect to the vpn"
"""

from __future__ import annotations

import argparse
import json

from llm_distillation_router.data.download import load_huggingface, load_sample
from llm_distillation_router.data.format import write_splits
from llm_distillation_router.teacher.generate import enrich


def cmd_prepare_data(args: argparse.Namespace) -> None:
    if args.hf_dataset:
        rows = load_huggingface(args.hf_dataset, args.text_field, args.category_field)
        print(f"Loaded {len(rows)} tickets from {args.hf_dataset}")
    else:
        rows = load_sample()
        print(f"Loaded {len(rows)} tickets from the bundled sample (no download, $0)")

    rows = enrich(rows)
    source = rows[0].get("teacher_source", "offline") if rows else "offline"
    print(f"Enriched with rationales via teacher provider: {source}")

    n_train, n_test = write_splits(rows, test_size=args.test_size)
    print(f"Wrote {n_train} train / {n_test} test examples to data/processed/")

    # Fit the offline student now so the API and eval are ready to go.
    from llm_distillation_router.serve.engine import OfflineStudentEngine

    OfflineStudentEngine(auto_train=False).train()
    print("Trained offline student model -> artifacts/student_offline.joblib")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from llm_distillation_router.eval.harness import run

    results = run()
    print(f"\nEvaluated {results['n_test']} held-out tickets\n")

    header = f"{'pipeline':<22}{'acc':>8}{'macro F1':>10}{'p50 ms':>10}{'$/1k':>10}"
    print(header)
    print("-" * len(header))
    for name, scores in results["pipelines"].items():
        print(
            f"{name:<22}"
            f"{scores['accuracy']:>8.3f}"
            f"{scores['macro_f1']:>10.3f}"
            f"{scores['latency_ms']['p50']:>10.2f}"
            f"{scores['cost_per_1k_tickets_usd']:>10.4f}"
        )

    roi = results["roi"]
    print(
        f"\nFine-tuning lifted the student +{roi['lift_over_zero_shot_pts']} pts over "
        f"zero-shot and +{roi['lift_over_few_shot_pts']} pts over few-shot, "
        f"at {roi['student_p50_latency_ms']} ms/ticket and $0 marginal cost "
        f"(hosted teacher: ${roi['cost_per_1k_hosted_teacher_usd']}/1k tickets)."
    )
    if roi.get("caveat"):
        print(f"\nNote: {roi['caveat']}")
    else:
        print(
            f"Student retains {roi['accuracy_retained_pct']}% of teacher accuracy "
            f"at {roi['latency_speedup_x']}x the speed."
        )
    print("\nFull report -> evaluation_results.json")


def cmd_sweep_threshold(args: argparse.Namespace) -> None:
    """Show the coverage/precision trade-off so the abstain threshold is a chosen number."""
    from llm_distillation_router.data.format import read_split
    from llm_distillation_router.paths import TEST_JSONL
    from llm_distillation_router.serve.engine import OfflineStudentEngine

    engine = OfflineStudentEngine()
    rows = read_split(TEST_JSONL)
    scored = [(engine._infer(r["text"]), r["category"]) for r in rows]

    print(f"{'threshold':>10}{'escalated':>12}{'acc_routed':>13}{'acc_overall':>13}")
    print("-" * 48)
    for threshold in [0.0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        routed = [(c, g) for (c, conf), g in scored if conf >= threshold]
        hits = sum(1 for c, g in routed if c == g)
        print(
            f"{threshold:>10.2f}"
            f"{100 * (len(scored) - len(routed)) / len(scored):>11.0f}%"
            f"{(hits / len(routed) if routed else 0):>13.3f}"
            f"{hits / len(scored):>13.3f}"
        )


def cmd_route(args: argparse.Namespace) -> None:
    from llm_distillation_router.serve.engine import get_default_engine

    prediction = get_default_engine().predict(args.text)
    print(json.dumps(prediction.model_dump(), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-distillation-router")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-data", help="Build train/test splits and fit the student.")
    prep.add_argument("--hf-dataset", default=None, help="Optional Hugging Face dataset id.")
    prep.add_argument("--text-field", default="text")
    prep.add_argument("--category-field", default="category")
    prep.add_argument("--test-size", type=int, default=28)
    prep.set_defaults(func=cmd_prepare_data)

    ev = sub.add_parser("evaluate", help="Score all four pipelines on the held-out set.")
    ev.set_defaults(func=cmd_evaluate)

    sweep = sub.add_parser(
        "sweep-threshold", help="Show the abstain threshold coverage/precision trade-off."
    )
    sweep.set_defaults(func=cmd_sweep_threshold)

    route = sub.add_parser("route", help="Route a single ticket from the command line.")
    route.add_argument("text")
    route.set_defaults(func=cmd_route)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
