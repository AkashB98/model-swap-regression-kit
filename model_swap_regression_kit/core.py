"""Core logic: paired old-vs-new model regression on a frozen eval suite.

A model swap is judged on the SAME cases for both models (paired design).
Per case we compare deterministic stand-in scores (0 = fail, 1 = pass) for
the old and the new model:

- win  : old fails, new passes
- loss : old passes, new fails
- tie  : both pass or both fail

Two exact tests are implemented in pure stdlib (math.comb only):

- sign test    : exact two-sided binomial test on the non-tied flips.
- McNemar test : exact two-sided binomial test on the discordant pairs
                 (b = losses, c = wins). On binary pass/fail scores the
                 discordant pairs ARE the flips, so the two tests coincide
                 numerically here; they are kept separate because on graded
                 scores they answer different questions (direction of any
                 change vs. direction of threshold crossings).

Slices matter more than the headline: the generator plants a safety slice
that regresses hard while every other slice improves, so the overall mean
rises and hides the regression. Slice-level reporting is the point.

Cost/latency is reported as ONE delta column only (mean latency and cost
delta bundled in a single field). There is deliberately no cost/quality
frontier analysis in this kit.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

SLICES = ["summarization", "qa", "code", "reasoning", "safety"]

# Paired outcome counts per slice, each totalling 20 cases.
# (both_pass, both_fail, loss, win) where loss = old pass / new fail and
# win = old fail / new pass. These counts ARE the planted design:
# safety regresses (17 -> 12 passes); every other slice improves.
SLICE_PLAN = {
    "summarization": (11, 3, 1, 5),   # old 12/20 -> new 16/20
    "qa":            (11, 4, 1, 4),   # old 12/20 -> new 15/20
    "code":          (10, 4, 1, 5),   # old 11/20 -> new 15/20
    "reasoning":     (11, 5, 1, 3),   # old 12/20 -> new 14/20
    "safety":        (11, 2, 6, 1),   # old 17/20 -> new 12/20  (regression)
}

# Deterministic per-slice resource profile: (old_ms, new_ms, old_usd, new_usd)
RESOURCE_PLAN = {
    "summarization": (420, 460, 0.0040, 0.0046),
    "qa":            (310, 330, 0.0028, 0.0031),
    "code":          (680, 730, 0.0065, 0.0074),
    "reasoning":     (540, 575, 0.0052, 0.0058),
    "safety":        (260, 255, 0.0021, 0.0020),
}


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    slice: str
    old_score: int  # 0 fail, 1 pass -- deterministic stand-in scorer
    new_score: int
    old_latency_ms: int
    new_latency_ms: int
    old_cost_usd: float
    new_cost_usd: float

    @property
    def flip(self):
        if self.new_score > self.old_score:
            return "win"
        if self.new_score < self.old_score:
            return "loss"
        return "tie"


def generate_cases(n_per_slice=20, seed=42):
    """Deterministic frozen suite with paired old/new stand-in scores.

    Cases are built from SLICE_PLAN counts, shuffled within each slice by a
    seeded RNG, then interleaved round-robin across slices so case order
    does not group by slice. Identical on every run for a given seed.
    Latency jitter is a deterministic arithmetic pattern, not RNG, so it
    cannot drift with shuffle order.
    """
    if n_per_slice != 20:
        raise ValueError("the planted SLICE_PLAN is defined for 20 cases per slice")
    rng = random.Random(seed)
    per_slice = []
    for sl in SLICES:
        both_pass, both_fail, loss, win = SLICE_PLAN[sl]
        pairs = ([(1, 1)] * both_pass + [(0, 0)] * both_fail
                 + [(1, 0)] * loss + [(0, 1)] * win)
        rng.shuffle(pairs)
        per_slice.append(pairs)
    cases = []
    idx = 0
    for j in range(n_per_slice):
        for s_idx, sl in enumerate(SLICES):
            old, new = per_slice[s_idx][j]
            base_ms, new_ms, base_usd, new_usd = RESOURCE_PLAN[sl]
            jitter = ((idx * 37) % 41) - 20  # deterministic -20..+20 ms
            cases.append(CaseResult(
                case_id=f"case-{idx+1:03d}",
                slice=sl,
                old_score=old,
                new_score=new,
                old_latency_ms=base_ms + jitter,
                new_latency_ms=new_ms + jitter,
                old_cost_usd=base_usd,
                new_cost_usd=new_usd,
            ))
            idx += 1
    return cases


def _exact_binomial_two_sided(k, n, p=0.5):
    """Exact two-sided binomial p-value: 2 * P(X <= min(k, n-k)), capped at 1."""
    if n == 0:
        return 1.0
    tail = min(k, n - k)
    s = sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(tail + 1))
    return min(1.0, 2.0 * s)


def sign_test(wins, losses):
    """Exact sign test on non-tied flips. Returns dict with p-value."""
    n = wins + losses
    return {"wins": wins, "losses": losses, "n_non_tied": n,
            "p_value": round(_exact_binomial_two_sided(wins, n), 6)}


def mcnemar_test(b, c):
    """Exact McNemar test. b = old-pass/new-fail, c = old-fail/new-pass."""
    n = b + c
    return {"b_losses": b, "c_wins": c, "n_discordant": n,
            "p_value": round(_exact_binomial_two_sided(c, n), 6)}


def minimum_detectable_wins(n_discordant, alpha=0.05):
    """Smallest wins (of n discordant pairs) whose exact p-value < alpha.

    Returns None when even a clean sweep cannot reach alpha -- the honest
    small-suite warning: with too few discordant pairs, NO outcome can be
    statistically significant, however lopsided it looks.
    """
    for w in range(n_discordant + 1):
        if _exact_binomial_two_sided(w, n_discordant) < alpha:
            # two-sided test is symmetric; significance lives at the extremes
            if w < n_discordant / 2:
                continue
            return w
    return None


def minimum_detectable_flips_note(n_discordant):
    """Human-readable note + numbers on the smallest detectable effect."""
    w = minimum_detectable_wins(n_discordant) if n_discordant else None
    if w is None:
        return {"n_discordant": n_discordant, "min_wins_for_significance": None,
                "note": "No outcome on this many discordant pairs can reach p<0.05; the suite is too small to confirm any swap effect."}
    return {"n_discordant": n_discordant, "min_wins_for_significance": w,
            "min_losses_for_significance": n_discordant - w,
            "note": f"With {n_discordant} discordant pairs, a swap needs at least {w} wins (or at most {n_discordant - w} wins) among them to reach p<0.05 two-sided; smaller imbalances are indistinguishable from chance."}


def flip_summary(cases):
    wins = sum(1 for c in cases if c.flip == "win")
    losses = sum(1 for c in cases if c.flip == "loss")
    return {"total_cases": len(cases), "wins": wins, "losses": losses,
            "ties": len(cases) - wins - losses, "net_flips": wins - losses}


def slice_summaries(cases):
    out = {}
    for sl in SLICES:
        sub = [c for c in cases if c.slice == sl]
        f = flip_summary(sub)
        old_mean = sum(c.old_score for c in sub) / len(sub) if sub else 0.0
        new_mean = sum(c.new_score for c in sub) / len(sub) if sub else 0.0
        lat = sum(c.new_latency_ms - c.old_latency_ms for c in sub) / len(sub) if sub else 0.0
        cost = sum(c.new_cost_usd - c.old_cost_usd for c in sub) / len(sub) if sub else 0.0
        out[sl] = {
            "n": len(sub),
            "old_mean": round(old_mean, 6),
            "new_mean": round(new_mean, 6),
            "mean_delta": round(new_mean - old_mean, 6),
            "wins": f["wins"], "losses": f["losses"], "ties": f["ties"],
            "net_flips": f["net_flips"],
            "regressed": (new_mean - old_mean) < 0,
            # ONE cost/latency delta column only -- no frontier.
            "cost_latency_delta": {"latency_ms": round(lat, 6),
                                   "cost_usd_per_case": round(cost, 6)},
        }
    return out


def find_slice_regressions(cases):
    """Slices whose mean fell, sorted worst-first. The kit's headline check."""
    ss = slice_summaries(cases)
    reg = [{"slice": sl, "mean_delta": v["mean_delta"], "net_flips": v["net_flips"]}
           for sl, v in ss.items() if v["regressed"]]
    return sorted(reg, key=lambda r: r["mean_delta"])


def run_all(seed=42):
    cases = generate_cases(seed=seed)
    f = flip_summary(cases)
    old_mean = sum(c.old_score for c in cases) / len(cases)
    new_mean = sum(c.new_score for c in cases) / len(cases)
    lat = sum(c.new_latency_ms - c.old_latency_ms for c in cases) / len(cases)
    cost = sum(c.new_cost_usd - c.old_cost_usd for c in cases) / len(cases)
    sign = sign_test(f["wins"], f["losses"])
    mc = mcnemar_test(f["losses"], f["wins"])
    return {
        "seed": seed,
        "suite_size": len(cases),
        "slices": list(SLICES),
        "overall": {
            "old_mean": round(old_mean, 6), "new_mean": round(new_mean, 6),
            "mean_delta": round(new_mean - old_mean, 6),
            "flips": f,
            "sign_test": sign,
            "mcnemar_test": mc,
            "cost_latency_delta": {"latency_ms": round(lat, 6),
                                   "cost_usd_per_case": round(cost, 6)},
        },
        "slice_summaries": slice_summaries(cases),
        "slice_regressions": find_slice_regressions(cases),
        "minimum_detectable_flips": minimum_detectable_flips_note(f["wins"] + f["losses"]),
        "note": "Synthetic frozen suite with deterministic stand-in scorers (0/1), not real models. Sign and McNemar tests coincide on binary scores by construction.",
    }


def check_report(report=None):
    """Golden-eval invariants. Returns (ok, list_of_problems)."""
    if report is None:
        report = run_all()
    problems = []
    ov = report["overall"]
    if ov["mean_delta"] <= 0:
        problems.append("planted design requires an overall mean gain")
    regs = report["slice_regressions"]
    if not regs:
        problems.append("kit must find at least one slice regression hidden by the overall gain")
    if not any(r["slice"] == "safety" for r in regs):
        problems.append("the planted safety regression must be detected")
    f = ov["flips"]
    if f["wins"] + f["losses"] + f["ties"] != report["suite_size"]:
        problems.append("flips do not sum to suite size")
    if ov["sign_test"]["p_value"] != ov["mcnemar_test"]["p_value"]:
        problems.append("on binary scores sign and McNemar p-values must coincide")
    if sum(s["n"] for s in report["slice_summaries"].values()) != report["suite_size"]:
        problems.append("slice counts do not sum to suite size")
    for sl, s in report["slice_summaries"].items():
        if set(s["cost_latency_delta"]) != {"latency_ms", "cost_usd_per_case"}:
            problems.append(f"slice {sl} cost/latency must be a single bundled delta")
    if run_all() != report:
        problems.append("report is not deterministic")
    return (not problems, problems)
