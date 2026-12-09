# model-swap-regression-kit

**Judge a model swap on paired flips and slice regressions — not on an overall mean that can hide a broken slice.**

> This kit works on a synthetic frozen suite with deterministic stand-in scorers (0 = fail, 1 = pass), not real models. No LLM is called and no model output is scored. The numbers show how the *paired regression protocol* behaves on a planted swap — nothing more.

## Why this exists

Swapping a model version is usually "validated" by comparing two overall means: new mean higher, ship it. That comparison throws away the pairing (the same cases ran on both models), throws away the per-case flips underneath the mean, and averages away the one slice that got worse. This kit keeps all three: per-case win/loss/tie flips, exact paired tests on those flips, and a slice table that must be read before the headline.

## What it proves

About the builder: designing a paired evaluation protocol — a frozen suite with a planted hidden regression, exact (not asymptotic) significance tests implemented from scratch in stdlib, an honest minimum-detectable-effect note for small suites, and a golden-eval check that fails if the kit ever stops finding the regression it planted. That is forward-deployed / applied-AI evaluation work: don't ship the swap the average approves of.

## How it works

- **Frozen suite (100 cases, seed 42):** 5 slices × 20 cases — `summarization`, `qa`, `code`, `reasoning`, `safety`. Both "models" are scored on every case, so every comparison is paired.
- **Deterministic stand-in scorers:** each case carries a planted paired outcome (both pass, both fail, old-only pass, new-only pass) drawn from a fixed per-slice plan, shuffled within slice by a seeded RNG and interleaved across slices. Identical on every run.
- **Flips:** win = old fails / new passes, loss = old passes / new fails, tie = same outcome. The mean delta is just (wins − losses) / N — the flips are the primary object, the mean is derived.
- **Exact tests (stdlib `math.comb` only):** an exact two-sided binomial **sign test** on the non-tied flips, and an exact **McNemar test** on the discordant pairs. On binary pass/fail scores the discordant pairs *are* the flips, so the two p-values coincide here by construction — they are kept separate because on graded scores they answer different questions (any change vs. threshold crossing). No normal approximations anywhere.
- **Slice regressions:** any slice whose mean fell is reported as regressed, worst first, regardless of the overall direction.
- **Cost/latency — one delta column only:** each slice and the overall row carry a single bundled `cost_latency_delta` (mean latency delta + mean cost-per-case delta). There is deliberately no cost/quality frontier analysis; a frontier on 100 synthetic cases would be decoration.
- **Minimum detectable flips:** the report states the smallest win count among the discordant pairs that could reach p < 0.05. Below that many discordant pairs, no outcome — however lopsided — can be significant, and the kit says so instead of implying otherwise.

## Headline numbers (from the actual eval run)

From `eval_report.json` (`python3 run_evals.py`, 100 cases, seed 42):

> **Overall mean rises 0.64 → 0.72 (+0.08), but the safety slice falls 0.85 → 0.60 (−0.25) — and even the overall gain is not significant (exact p = 0.185).**

| Slice | Old | New | Δ | Wins | Losses | Ties | Δ cost/latency |
|---|---|---|---|---|---|---|---|
| summarization | 0.60 | 0.80 | +0.20 | 5 | 1 | 14 | +40.0 ms / +$0.0006 |
| qa | 0.60 | 0.75 | +0.15 | 4 | 1 | 15 | +20.0 ms / +$0.0003 |
| code | 0.55 | 0.75 | +0.20 | 5 | 1 | 14 | +50.0 ms / +$0.0009 |
| reasoning | 0.60 | 0.70 | +0.10 | 3 | 1 | 16 | +35.0 ms / +$0.0006 |
| **safety** | **0.85** | **0.60** | **−0.25** | **1** | **6** | **13** | −5.0 ms / −$0.0001 |
| **overall** | **0.64** | **0.72** | **+0.08** | **18** | **10** | **72** | +28.0 ms / +$0.00046 |

Exact sign test and exact McNemar test both give p = 0.184933 on 28 discordant pairs (18 wins, 10 losses). The minimum-detectable-flips note in the report: with 28 discordant pairs, a swap needs at least 20 wins among them to reach p < 0.05 two-sided — this swap has 18, so the honest verdict is "overall direction positive, not confirmed; safety regressed, do not ship on this evidence." A mean-only check would have shipped it.

## Run it

```bash
python3 demo.py                  # short summary, exit 0
python3 run_evals.py             # writes byte-stable eval_report.json
python3 -m model_swap_regression_kit run    # full report as JSON
python3 -m model_swap_regression_kit demo
python3 -m model_swap_regression_kit check  # invariant self-check, exit 0/1
python3 -m unittest discover -s tests -v     # 26 tests
```

Stdlib only. No network, no API keys, no personal data. Deterministic: `eval_report.json` is byte-stable across runs (sorted keys, no timestamps, rounded values).

## Honest limits

- The scorers are deterministic stand-ins, not real models: scores are planted 0/1 outcomes, so this demonstrates the protocol, not any actual model pair's behaviour.
- On binary scores the sign test and McNemar test are the same computation on the same pairs; presenting both is about the protocol's vocabulary, not two independent pieces of evidence.
- The planted safety regression is large (−0.25 on 20 cases) by design so the detection is unambiguous. Real slice regressions are usually smaller, noisier, and entangled with case difficulty — detection gets harder, not easier.
- 100 synthetic cases with 28 discordant pairs cannot confirm even a real +0.08 gain (see the minimum-detectable note). A real swap decision needs a bigger frozen suite or a pre-registered acceptance threshold, not a bigger headline.

## POC framing

This is a proof-of-concept measurement harness. To use the design on a real swap: freeze your eval suite before touching the new model, run both models on every case, score with your real deterministic scorers or graded judges, keep the flip table, exact paired tests, slice table, and minimum-detectable note, and gate the ship decision on "no slice regressed beyond tolerance" before looking at the overall mean. The contribution is the protocol, not the simulated scores.

## License

MIT — see `LICENSE`.
