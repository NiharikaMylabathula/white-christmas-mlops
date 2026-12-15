"""Backtest the model, fit it, and promote it to the registry only if it earns it.

Backtest = expanding window by winter: train on earlier winters, test on the next one.
Skill = 1 - Brier(model) / Brier(climatology). Above 0 means we beat the historical base rate.
"""
import json
import sys
from datetime import UTC, datetime

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from snowcast.config import MODELS, PROCESSED, ROOT
from snowcast.features import (
    FEATURES,
    MM_FEATURES,
    add_station_dummies,
    build_table,
    climatology_table,
    model_features,
    multimodel_available,
    target_season,
)

BENCHMARK = "trailing15"  # what "skill" is measured against; bump if the definition changes


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))


def make_hgb():
    """Gradient-boosting challenger. Settings fixed in advance, never tuned on the test winters."""
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
        min_samples_leaf=200, random_state=0,
    )


def backtest(table: pd.DataFrame, make=make_model, features=FEATURES) -> pd.DataFrame:
    """Out-of-sample predictions for every winter except the first."""
    out = []
    for test_season in sorted(table["season"].unique())[1:]:
        train = table[table["season"] < test_season]
        test = table[table["season"] == test_season]
        if test.empty or train["snow"].nunique() < 2:
            continue
        model = make().fit(train[features], train["snow"])
        res = test[["station", "date", "lead", "season", "snow", "prior", "prior_long"]].copy()
        res["p_model"] = model.predict_proba(test[features])[:, 1]
        out.append(res)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def scores(df: pd.DataFrame) -> dict:
    bm = brier_score_loss(df["snow"], df["p_model"])
    bc = brier_score_loss(df["snow"], df["prior"])
    out = {"n": len(df), "brier_model": bm, "brier_clim": bc, "skill": 1 - bm / bc}
    if "prior_long" in df:
        bl = brier_score_loss(df["snow"], df["prior_long"])
        out["skill_vs_1991_2020"] = 1 - bm / bl
    return out


def promote_if_better(model, metrics: dict, n_train: int, registry=MODELS, slot: str = "current",
                      features: list[str] | None = None, name: str = "logistic_regression",
                      max_lead: int = 7) -> tuple[bool, str]:
    """File-based registry with named slots (current = champion, fallback, challenger).
    A candidate must beat climatology AND the skill of the model already in its slot."""
    registry.mkdir(parents=True, exist_ok=True)
    slot_path = registry / f"{slot}.json"
    current = json.loads(slot_path.read_text()) if slot_path.exists() else None
    if current is not None and current.get("benchmark") != BENCHMARK:
        current = None  # skill was measured against a different benchmark: not comparable
    skill = metrics["skill"]
    if skill <= 0:
        return False, f"{slot}: rejected, skill {skill:+.3f} does not beat climatology"
    if current is not None and skill <= current["skill"]:
        return False, f"{slot}: rejected, skill {skill:+.3f} <= current model's {current['skill']:+.3f}"
    version = 1 if current is None else current["version"] + 1
    prefix = "model" if slot == "current" else slot
    fname = f"{prefix}_v{version}.joblib"
    joblib.dump(model, registry / fname)
    slot_path.write_text(json.dumps({
        "version": version,
        "slot": slot,
        "model": name,
        "file": fname,
        "benchmark": BENCHMARK,
        "skill": skill,
        "brier_model": metrics["brier_model"],
        "brier_clim": metrics["brier_clim"],
        "n_train": n_train,
        "max_lead": max_lead,
        "features": features or FEATURES,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }, indent=2))
    return True, f"{slot}: promoted model v{version} (skill {skill:+.3f})"


def log_mlflow(metrics: dict, promoted: bool, reason: str, variant: str = "champion",
               features: list[str] | None = None, model: str = "logistic_regression") -> None:
    try:
        import mlflow
    except ImportError:
        print("(mlflow not installed: skipping experiment tracking. pip install -e '.[ml]')")
        return
    try:
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("snowcast")
        with mlflow.start_run():
            mlflow.log_params({"variant": variant, "model": model, "n_features": len(features or FEATURES)})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.set_tags({"promoted": str(promoted), "gate": reason})
            if (PROCESSED / "backtest.csv").exists():
                mlflow.log_artifact(str(PROCESSED / "backtest.csv"))
    except Exception as e:  # tracking must never break training
        print(f"(mlflow logging failed: {type(e).__name__}: {e})")


def _report(title: str, bt: pd.DataFrame) -> dict:
    overall = scores(bt)
    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    winters = [int(x) for x in sorted(bt["season"].unique())]
    print(f"\n=== {title}: backtest on winters {winters}, {overall['n']:,} out-of-sample rows ===")
    print(f"Brier: model {overall['brier_model']:.4f} | trailing-15 climatology {overall['brier_clim']:.4f}")
    print(f"Skill vs trailing-15 climatology (the benchmark that counts): {overall['skill']:+.3f}")
    print(f"Skill vs fixed 1991-2020 normals (easier benchmark): {overall['skill_vs_1991_2020']:+.3f}")
    print("By lead time:")
    print(pd.DataFrame([{"lead": k, **scores(g)} for k, g in bt.groupby("lead")])
          .to_string(index=False, float_format=fmt))
    print("By station:")
    print(pd.DataFrame([{"station": k, "skill": scores(g)["skill"]} for k, g in bt.groupby("station")])
          .to_string(index=False, float_format=fmt))
    return overall


def _train_one(slot: str, title: str, table: pd.DataFrame, make, feats: list[str], name: str) -> bool:
    bt = backtest(table, make, feats)
    if bt.empty:
        sys.exit("Not enough winters of data for a backtest (need at least 2).")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    bt.to_csv(PROCESSED / f"backtest_{slot}.csv", index=False)
    overall = _report(title, bt)
    final = make().fit(table[feats], table["snow"])
    ok, reason = promote_if_better(final, overall, len(table), MODELS, slot=slot, features=feats,
                                   name=name, max_lead=int(table["lead"].max()))
    print(f"Registry gate -> {reason}")
    log_mlflow(overall, ok, reason, variant=slot, features=feats, model=name)
    return ok


def main() -> None:
    use_mm = multimodel_available()
    table = build_table(multimodel=use_mm)
    codes = sorted(table["station"].unique())
    table = add_station_dummies(table, codes)
    MODELS.mkdir(parents=True, exist_ok=True)
    climatology_table(target_season()).to_csv(MODELS / "climatology.csv", index_label="mmdd")

    feats_c = model_features(codes, multimodel=False)
    if not use_mm:
        print("Multi-model data not found (run `make multimodel`): training the station-effects model only.")
        _train_one("current", "Station-effects logistic regression", table, make_model, feats_c, "logistic")
        return
    _train_one("fallback", "Fallback: station-effects logistic (all leads 1-7)", table, make_model, feats_c,
               "logistic")
    mm_rows = table.dropna(subset=MM_FEATURES)  # leads 1-6: the other models have no 7-day archive
    feats_e = model_features(codes, multimodel=True)
    _train_one("current", "Champion: multi-model logistic (leads 1-6)", mm_rows, make_model,
               feats_e, "logistic")
    _train_one("challenger", "Shadow: multi-model boosting (leads 1-6)", mm_rows, make_hgb,
               feats_e, "hist_gradient_boosting")


if __name__ == "__main__":
    main()
