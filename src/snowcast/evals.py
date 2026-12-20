"""Overfitting checks for the champion model (logistic regression + station effects + multi-model inputs).

`make evals` prints these and writes docs/EVALS.md:

1. Train vs test gap      Does the model do much better on data it trained on than on unseen winters?
2. Walk-forward by winter Is the skill positive in every held-out winter, with a block-bootstrap range?
3. Label-shuffle test     Scramble the training labels. Average skill must collapse to about zero. If it
                          does not, the model is reading the answer from somewhere other than the labels it
                          was given (for example the label column itself ended up among the inputs).
4. Feature-shuffle test   Scramble one group of inputs at prediction time. The drop shows how much the model
                          really uses it (the multi-model inputs should matter).
5. Learning curve         Train on 25-100% of the history. Still climbing means more data would help.

The pass/fail limits below are fixed in advance, not tuned. Caveat that no check can remove: the champion was
picked by comparing variants on these same winters, so only the Dec 25 grading is a fully clean test.
"""
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from snowcast.config import ROOT
from snowcast.experiments import station_dummies
from snowcast.features import FEATURES_EXTRA, MM_FEATURES, build_table, multimodel_available
from snowcast.train import backtest, make_hgb, make_model, scores

REPORT = ROOT / "docs" / "EVALS.md"
GAP_LIMIT = 0.10      # in-sample skill minus held-out skill; above this the model is memorizing
SHUFFLE_LIMIT = 0.02  # skill allowed after scrambling the training labels
DROP_NEEDED = 0.05    # skill a real input group must be worth when it is scrambled
CURVE_GAIN = 0.02     # skill gained from doubling the training data that counts as "still improving"
KEEP = ["station", "date", "snow", "prior", "prior_long"]


def prepare(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """The champion's rows and inputs. Falls back to no multi-model inputs if they are not available."""
    t, st = station_dummies(table)
    has_mm = all(c in t.columns for c in MM_FEATURES)
    if has_mm:
        t = t.dropna(subset=MM_FEATURES)
    return t, [*FEATURES_EXTRA, *st, *(MM_FEATURES if has_mm else [])], st


def _seasons(t: pd.DataFrame) -> list:
    return sorted(t["season"].unique())[1:]  # the first winter is train-only


def _usable(train: pd.DataFrame, test: pd.DataFrame) -> bool:
    return not test.empty and train["snow"].nunique() == 2


def _week(dates: pd.Series) -> pd.Series:
    return (pd.to_datetime(dates) - pd.Timestamp("2000-01-01")).dt.days // 7


def generalization_gap(t: pd.DataFrame, make, feats: list[str]) -> pd.DataFrame:
    rows = []
    for se in _seasons(t):
        train, test = t[t["season"] < se], t[t["season"] == se]
        if not _usable(train, test):
            continue
        m = make().fit(train[feats], train["snow"])
        tr = train.assign(p_model=m.predict_proba(train[feats])[:, 1])
        te = test.assign(p_model=m.predict_proba(test[feats])[:, 1])
        rows.append({"test_winter": int(se), "n_train": len(train),
                     "in_sample": scores(tr)["skill"], "held_out": scores(te)["skill"]})
    out = pd.DataFrame(rows)
    out["gap"] = out["in_sample"] - out["held_out"]
    return out


def skill_with_range(bt: pd.DataFrame, n_boot: int = 400, seed: int = 0) -> tuple[float, float, float]:
    """Skill plus a 90% block-bootstrap range (7-day blocks: neighbouring days share weather)."""
    block = _week(bt["date"])
    se_model = ((bt["snow"] - bt["p_model"]) ** 2).groupby(block).sum().to_numpy()
    se_bench = ((bt["snow"] - bt["prior"]) ** 2).groupby(block).sum().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(se_model), size=(n_boot, len(se_model)))
    boot = 1 - se_model[idx].sum(axis=1) / se_bench[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [5, 95])
    return float(1 - se_model.sum() / se_bench.sum()), float(lo), float(hi)


def walk_forward(t: pd.DataFrame, make, feats: list[str]) -> pd.DataFrame:
    bt = backtest(t, make, feats)
    rows = []
    for se, g in bt.groupby("season"):
        skill, lo, hi = skill_with_range(g)
        rows.append({"test_winter": int(se), "n": len(g), "skill": skill, "low": lo, "high": hi})
    skill, lo, hi = skill_with_range(bt)
    rows.append({"test_winter": "all", "n": len(bt), "skill": skill, "low": lo, "high": hi})
    return pd.DataFrame(rows)


def label_shuffle(t: pd.DataFrame, make, feats: list[str], seeds=(0, 1, 2)) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        rng, parts = np.random.default_rng(seed), []
        for se in _seasons(t):
            train, test = t[t["season"] < se].copy(), t[t["season"] == se]
            if not _usable(train, test):
                continue
            train["snow"] = rng.permutation(train["snow"].to_numpy())
            res = test[KEEP].copy()
            res["p_model"] = make().fit(train[feats], train["snow"]).predict_proba(test[feats])[:, 1]
            parts.append(res)
        rows.append({"seed": seed, "skill": scores(pd.concat(parts))["skill"]})
    return pd.DataFrame(rows)


def feature_shuffle(t: pd.DataFrame, make, feats: list[str], groups: dict[str, list[str]],
                    seed: int = 0) -> pd.DataFrame:
    """Fit once per winter, then score the held-out winter intact and with one input group scrambled."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[pd.DataFrame]] = {"intact": [], **{name: [] for name in groups}}
    for se in _seasons(t):
        train, test = t[t["season"] < se], t[t["season"] == se]
        if not _usable(train, test):
            continue
        model = make().fit(train[feats], train["snow"])
        for name, cols in {"intact": [], **groups}.items():
            x = test[feats].copy()
            if cols:
                x[cols] = x[cols].to_numpy()[rng.permutation(len(x))]  # rows move together
            res = test[KEEP].copy()
            res["p_model"] = model.predict_proba(x)[:, 1]
            parts[name].append(res)
    out = pd.DataFrame([{"scrambled": name if name != "intact" else "(nothing)",
                         "skill": scores(pd.concat(p))["skill"]} for name, p in parts.items()])
    out["drop"] = out["skill"].iloc[0] - out["skill"]
    return out


def learning_curve(t: pd.DataFrame, make, feats: list[str], fracs=(0.25, 0.5, 0.75, 1.0),
                   seeds=(0, 1, 2)) -> pd.DataFrame:
    """Held-out skill when training on a fraction of the history, sampled by whole weeks."""
    rows = []
    for frac in fracs:
        skills = []
        for seed in (seeds if frac < 1 else (0,)):
            rng, parts = np.random.default_rng(seed), []
            for se in _seasons(t):
                train, test = t[t["season"] < se], t[t["season"] == se]
                if frac < 1:
                    weeks = _week(train["date"])
                    keep = rng.choice(weeks.unique(), size=max(1, int(frac * weeks.nunique())), replace=False)
                    train = train[weeks.isin(keep)]
                if not _usable(train, test):
                    continue
                res = test[KEEP].copy()
                res["p_model"] = make().fit(train[feats], train["snow"]).predict_proba(test[feats])[:, 1]
                parts.append(res)
            skills.append(scores(pd.concat(parts))["skill"])
        rows.append({"share_of_history": f"{frac:.0%}", "skill": float(np.mean(skills))})
    return pd.DataFrame(rows)


def verdicts(gap: pd.DataFrame, walk: pd.DataFrame, shuffled: pd.DataFrame, fshuffle: pd.DataFrame,
             curve: pd.DataFrame, has_mm: bool) -> dict[str, tuple[str, str]]:
    out = {}
    g = float(gap["gap"].mean())
    out["Train vs test gap"] = ("PASS" if g < GAP_LIMIT else "REVIEW",
                                f"mean gap {g:+.3f} (limit {GAP_LIMIT:.2f})")
    seasons = walk[walk["test_winter"] != "all"]
    ok = bool((seasons["low"] > 0).all())
    out["Walk-forward by winter"] = ("PASS" if ok else "REVIEW",
                                     "positive in every held-out winter" if ok
                                     else "at least one winter's range includes zero")
    avg = float(shuffled["skill"].mean())
    out["Label-shuffle test"] = ("PASS" if avg <= SHUFFLE_LIMIT else "SUSPECT",
                                 f"average skill with scrambled labels {avg:+.3f} "
                                 f"(limit {SHUFFLE_LIMIT:+.2f})")
    if has_mm:
        d = float(fshuffle.loc[fshuffle["scrambled"] == "multi-model inputs", "drop"].iloc[0])
        out["Feature-shuffle test"] = ("PASS" if d >= DROP_NEEDED else "REVIEW",
                                       f"scrambling the multi-model inputs costs {d:.3f} skill "
                                       f"(a real input should cost at least {DROP_NEEDED:.2f})")
    half, full = float(curve["skill"].iloc[1]), float(curve["skill"].iloc[-1])
    out["Learning curve"] = ("INFO", f"skill {half:+.3f} at 50% of the history, {full:+.3f} at 100%: "
                             + ("still improving, so more data should help" if full - half > CURVE_GAIN
                                else "close to flat, so more history would add little"))
    return out


def _md(df: pd.DataFrame, fmt: str = "{:+.3f}") -> str:
    def cell(v):
        return fmt.format(v) if isinstance(v, float) else str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False))


def render(sections: dict[str, pd.DataFrame], verdict: dict[str, tuple[str, str]], n_rows: int,
           winters: list, has_mm: bool) -> str:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Overfitting checks", "",
             f"Generated {stamp}. Champion: logistic regression with station effects"
             + (" and multi-model inputs" if has_mm else "") + f". {n_rows:,} rows; held-out winters "
             f"{', '.join(str(int(w)) for w in winters)} (named by the year the winter starts; the latest is "
             "still in progress).", "", "## Summary", "",
             _md(pd.DataFrame([{"check": k, "result": v[0], "detail": v[1]}
                               for k, v in verdict.items()])), "",
             "Skill = 1 minus (model Brier score / trailing-15-winter climatology Brier score). "
             "Limits are fixed in advance, not tuned.", ""]
    for title, df in sections.items():
        lines += [f"## {title}", "", _md(df), ""]
    lines += ["_Caveat: the champion was chosen by comparing several variants on these same winters, so the "
              "scores above are slightly optimistic. The Dec 25 grading against NOAA is the only fully "
              "clean test._", ""]
    return "\n".join(lines)


def main() -> None:
    use_mm = multimodel_available()
    t, feats, st = prepare(build_table(multimodel=use_mm))
    has_mm = all(c in feats for c in MM_FEATURES)
    kind = "with" if has_mm else "WITHOUT"
    print(f"Champion inputs: {len(feats)} ({kind} multi-model) | {len(t):,} rows\n")

    gap = generalization_gap(t, make_model, feats)
    gap_hgb = generalization_gap(t, make_hgb, feats)
    walk = walk_forward(t, make_model, feats)
    shuffled = label_shuffle(t, make_model, feats)
    groups = {"station effects": st, **({"multi-model inputs": MM_FEATURES} if has_mm else {})}
    fshuffle = feature_shuffle(t, make_model, feats, groups)
    curve = learning_curve(t, make_model, feats)
    verdict = verdicts(gap, walk, shuffled, fshuffle, curve, has_mm)

    sections = {
        "1. Train vs test gap (champion, logistic)": gap,
        "1b. Same check for the boosting challenger": gap_hgb,
        "2. Walk-forward by winter (90% block-bootstrap range)": walk,
        "3. Label-shuffle test": shuffled,
        "4. Feature-shuffle test": fshuffle,
        "5. Learning curve": curve,
    }
    for title, df in sections.items():
        print(f"{title}:\n{df.to_string(index=False, float_format=lambda x: f'{x:+.3f}')}\n")
    print("Summary:")
    for name, (status, detail) in verdict.items():
        print(f"  {status:8s} {name}: {detail}")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(sections, verdict, len(t), _seasons(t), has_mm))
    print(f"\nReport written to {REPORT}")


if __name__ == "__main__":
    main()
