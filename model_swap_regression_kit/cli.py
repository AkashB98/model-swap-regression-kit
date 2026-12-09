"""CLI: python -m model_swap_regression_kit run|demo|check"""
from __future__ import annotations
import argparse, json, sys
from .core import check_report, run_all

def main(argv=None):
    parser = argparse.ArgumentParser(prog="model-swap-regression-kit", description="Paired old-vs-new model regression on a frozen eval suite with exact tests and slice-level regression detection.")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("run", help="Run the full evaluation and print the report as JSON")
    sub.add_parser("demo", help="Print a short human-readable demo summary")
    sub.add_parser("check", help="Verify report invariants; exit 0 only if all pass")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        ok, problems = check_report()
        if ok:
            print("check: OK - overall gain present, planted safety slice regression detected, exact tests consistent, report deterministic.")
            return 0
        for p in problems:
            print(f"check: FAIL - {p}")
        return 1
    report = run_all()
    if args.cmd == "demo":
        ov = report["overall"]; f = ov["flips"]
        print("Model swap regression kit - demo (synthetic frozen suite, stand-in scorers)")
        print(f"  cases={report['suite_size']} old_mean={ov['old_mean']:.3f} new_mean={ov['new_mean']:.3f} delta={ov['mean_delta']:+.3f}")
        print(f"  flips: wins={f['wins']} losses={f['losses']} ties={f['ties']} net={f['net_flips']:+d}")
        print(f"  sign test p={ov['sign_test']['p_value']}  McNemar p={ov['mcnemar_test']['p_value']}")
        print(f"  HEADLINE: overall improves, but regressed slices: {[r['slice'] for r in report['slice_regressions']]}")
        for sl, s in report["slice_summaries"].items():
            d = s["cost_latency_delta"]
            print(f"    {sl}: delta={s['mean_delta']:+.3f} net_flips={s['net_flips']:+d} cost_latency_delta={d['latency_ms']:+.1f}ms/{d['cost_usd_per_case']:+.4f}usd")
        print(f"  note: {report['minimum_detectable_flips']['note']}")
        return 0
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    sys.exit(main())
