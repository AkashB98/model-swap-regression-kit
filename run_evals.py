#!/usr/bin/env python3
"""Run evals and write byte-stable eval_report.json (sorted keys, no timestamps)."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from model_swap_regression_kit.core import run_all

def main():
    report = run_all()
    out = pathlib.Path(__file__).parent / "eval_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    ov = report["overall"]; f = ov["flips"]
    print(f"cases={report['suite_size']} old_mean={ov['old_mean']} new_mean={ov['new_mean']} delta={ov['mean_delta']}")
    print(f"wins={f['wins']} losses={f['losses']} ties={f['ties']} net={f['net_flips']}")
    print(f"sign_p={ov['sign_test']['p_value']} mcnemar_p={ov['mcnemar_test']['p_value']}")
    print(f"slice_regressions={[r['slice'] for r in report['slice_regressions']]}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
