"""Compare model variants on the SAME time-based backtest, and check calibration.

  A  logistic regression (the deployed model)
  B  + physical interaction features (moisture x near-freezing air)
  C  + a per-station intercept
  D  gradient boosting on C's features (challenger)
  E  C + multi-model agreement/spread features        (only if `make multimodel` was run)
  F  D + multi-model agreement/spread features        (only if `make multimodel` was run)

Every variant is compared with A AND with the variant it builds on, using a block bootstrap
(7-day blocks), because 3 test winters is a small sample and neighbouring days share weather.
A difference whose range includes zero is NOT a win. All variants are scored on identical rows.
"""
import numpy as np
import pandas as pd

from snowcast.config import PROCESSED
from snowcast.features import (
    FEATURES,
    FEATURES_EXTRA,
    MM_FEATURES,
    add_station_dummies,
    build_table,
    multimodel_available,
    station_columns,
)
from snowcast.train import backtest, make_hgb, make_model, scores

BASE = "A_logit"
PARTNER = {
    "B_logit_interactions": BASE,
    "C_logit_station_effects": "B_logit_interactions",
    "D_boosting_challenger": "C_logit_station_effects",
    "E_logit_multimodel": "C_logit_station_effects",
    "F_boosting_multimodel": "E_logit_multimodel",
}
BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0001]


def station_dummies(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    codes = sorted(table["station"].unique())
    return add_station_dummies(table, codes), station_columns(codes)


def run_variants(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    t, st = station_dummies(table)
    has_mm = all(c in t.columns for c in MM_FEATURES)
    if has_mm:
        t = t.dropna(subset=MM_FEATURES)  # every variant is scored on the rows that have all inputs
    base = [*FEATURES_EXTRA, *st]
    variants = {
        BASE: (make_model, FEATURES),
        "B_logit_interactions": (make_model, FEATURES_EXTRA),
        "C_logit_station_effects": (make_model, base),
        "D_boosting_challenger": (make_hgb, base),
    }
    if has_mm:
        variants["E_logit_multimodel"] = (make_model, [*base, *MM_FEATURES])
        variants["F_boosting_multimodel"] = (make_hgb, [*base, *MM_FEATURES])
    results = {name: backtest(t, make, feats) for name, (make, feats) in variants.items()}
    ref = results[BASE].index
    assert all(r.index.equals(ref) for r in results.values()), "variants scored different rows"
    return results


def reliability(bt: pd.DataFrame) -> pd.DataFrame:
    """When the model says p, how often did it actually snow?"""
    g = bt.assign(bin=pd.cut(bt["p_model"], BINS, right=False)).groupby("bin", observed=True)
    return g.agg(n=("snow", "size"), predicted=("p_model", "mean"), observed=("snow", "mean")).reset_index()


def calibration_error(rel: pd.DataFrame) -> float:
    return float((rel["n"] * (rel["predicted"] - rel["observed"]).abs()).sum() / rel["n"].sum())


def plot_reliability(bt: pd.DataFrame, path, title="Reliability (out-of-sample, 3 test winters)") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    for label, sub in [("all lead times", bt), ("1-3 days ahead", bt[bt["lead"] <= 3])]:
        r = reliability(sub)
        ax.plot(r["predicted"], r["observed"], "o-", ms=4, label=label)
    ax.set_xlabel("predicted probability of snow")
    ax.set_ylabel("how often it actually snowed")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _boot_skills(results: dict[str, pd.DataFrame], n_boot: int = 500, seed: int = 0) -> dict[str, np.ndarray]:
    """Skill under resampled 7-day blocks of dates (same resample for every variant)."""
    ref = results[BASE]
    block = pd.to_datetime(ref["date"]).map(lambda d: d.toordinal() // 7)
    se_bench = ((ref["snow"] - ref["prior"]) ** 2).groupby(block).sum()
    idx = np.random.default_rng(seed).integers(0, len(se_bench), size=(n_boot, len(se_bench)))
    denom = se_bench.to_numpy()[idx].sum(axis=1)
    out = {}
    for name, bt in results.items():
        se = ((bt["snow"] - bt["p_model"]) ** 2).groupby(block).sum().reindex(se_bench.index).to_numpy()
        out[name] = 1 - se[idx].sum(axis=1) / denom
    return out


def _judge(a: np.ndarray, b: np.ndarray) -> tuple[str, str]:
    lo, hi = np.percentile(a - b, [5, 95])
    verdict = "BETTER" if lo > 0 else "WORSE" if hi < 0 else "within noise"
    return f"[{lo:+.3f}, {hi:+.3f}]", verdict


def compare(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    boot = _boot_skills(results)
    skill = {n: scores(bt)["skill"] for n, bt in results.items()}
    rows = []
    for name, bt in results.items():
        row = {"variant": name, "skill": skill[name], "brier": scores(bt)["brier_model"]}
        if name == BASE:
            row.update(vs_A=0.0, range_vs_A="", verdict_vs_A="(reference)")
        else:
            rng_a, ver_a = _judge(boot[name], boot[BASE])
            row.update(vs_A=skill[name] - skill[BASE], range_vs_A=rng_a, verdict_vs_A=ver_a)
        partner = PARTNER.get(name)
        if partner in results:
            rng_p, ver_p = _judge(boot[name], boot[partner])
            row.update(builds_on=partner, vs_that=skill[name] - skill[partner],
                       range_vs_that=rng_p, verdict_vs_that=ver_p)
        rows.append(row)
    return pd.DataFrame(rows)


def skill_by_lead(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = [{"variant": n, **{f"d{lead}": scores(g)["skill"] for lead, g in bt.groupby("lead")}}
            for n, bt in results.items()]
    return pd.DataFrame(rows)


def skill_by_station(results: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    rows = []
    for station in sorted(results[BASE]["station"].unique()):
        row = {"station": station}
        for n in names:
            bt = results[n]
            row[n] = scores(bt[bt["station"] == station])["skill"]
        rows.append(row)
    return pd.DataFrame(rows)


def best_variant(summary: pd.DataFrame) -> str:
    """Highest-skill variant that beats A, stepping back to the simpler variant it builds on
    whenever the extra complexity is not a clear win over it (simple beats complex on a tie)."""
    wins = summary[summary["verdict_vs_A"] == "BETTER"]
    if wins.empty:
        return BASE
    info = summary.set_index("variant")
    name = str(wins.sort_values("skill").iloc[-1]["variant"])
    while name in info.index and info.loc[name, "verdict_vs_that"] != "BETTER" and \
            isinstance(info.loc[name, "builds_on"], str) and info.loc[name, "builds_on"] != BASE:
        name = info.loc[name, "builds_on"]
    return name


def skill_by_season(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Does the gain show up in every test winter, or only in one?"""
    rows = [{"variant": n, **{f"winter_{int(se)}": scores(g)["skill"] for se, g in bt.groupby("season")}}
            for n, bt in results.items()]
    return pd.DataFrame(rows)


def main() -> None:
    use_mm = multimodel_available()
    table = build_table(multimodel=use_mm)
    results = run_variants(table)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    n_rows = len(results[BASE])
    print(f"Multi-model inputs: {'ON' if use_mm else 'OFF (run `make multimodel` to enable)'} | "
          f"{n_rows:,} out-of-sample rows per variant\n")

    summary = compare(results)
    summary.to_csv(PROCESSED / "experiments.csv", index=False)
    show = ["variant", "skill", "vs_A", "range_vs_A", "verdict_vs_A", "builds_on", "vs_that", "range_vs_that",
            "verdict_vs_that"]
    print("Skill vs trailing-15 climatology, and whether each gain is real or noise:")
    print(summary[show].astype(object).fillna("").to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    print("\nSkill by days ahead:")
    print(skill_by_lead(results).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    print("\nSkill by test winter (named by the year the winter STARTS; the latest is still in progress):")
    print(skill_by_season(results).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    best = best_variant(summary)
    print(f"\nChampion (best skill, stepping back to the simpler variant on a tie): {best}")
    print("\nSkill by station (A vs best):")
    names = [BASE] if best == BASE else [BASE, best]
    print(skill_by_station(results, names).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    shown = [BASE, best, *[v for v in ("E_logit_multimodel", "F_boosting_multimodel") if v in results]]
    for name in dict.fromkeys(shown):
        rel = reliability(results[name])
        print(f"\nReliability of {name} (calibration gap {calibration_error(rel):.3f}):")
        print(rel.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        plot_reliability(results[name], PROCESSED / f"reliability_{name}.png", title=f"Reliability: {name}")
    print(f"\nPlots saved in {PROCESSED}")


if __name__ == "__main__":
    main()
