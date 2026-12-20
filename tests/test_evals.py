import numpy as np

from snowcast import evals as ev
from snowcast.features import MM_FEATURES
from tests.test_experiments import _with_mm
from tests.test_model import _synthetic_table


def _prepared():
    t, feats, st = ev.prepare(_with_mm(_synthetic_table()))
    return t, feats, st


def test_prepare_uses_multimodel_inputs_when_present():
    t, feats, st = _prepared()
    assert set(MM_FEATURES) <= set(feats) and set(st) <= set(feats)
    t2, feats2, _ = ev.prepare(_synthetic_table())
    assert not set(MM_FEATURES) & set(feats2)


def test_generalization_gap_is_small_for_a_simple_model():
    t, feats, _ = _prepared()
    g = ev.generalization_gap(t, ev.make_model, feats)
    assert list(g["test_winter"]) == [2024, 2025, 2026]
    assert (g["in_sample"] > 0).all() and g["gap"].abs().max() < ev.GAP_LIMIT


def test_walk_forward_has_a_row_per_winter_plus_all_and_a_sane_range():
    t, feats, _ = _prepared()
    w = ev.walk_forward(t, ev.make_model, feats)
    assert w["test_winter"].tolist() == [2024, 2025, 2026, "all"]
    assert (w["low"] <= w["skill"]).all() and (w["skill"] <= w["high"]).all()
    assert (w["low"] > 0).all()  # the synthetic forecast carries real signal


def test_label_shuffle_collapses_skill_when_labels_are_scrambled():
    t, feats, _ = _prepared()
    real = ev.walk_forward(t, ev.make_model, feats).iloc[-1]["skill"]
    shuffled = ev.label_shuffle(t, ev.make_model, feats)
    assert real > 0.2 and shuffled["skill"].mean() <= ev.SHUFFLE_LIMIT


def test_label_shuffle_flags_a_model_that_reads_the_label_column():
    """If the label itself is among the inputs, scrambling the labels does not remove the skill."""
    t, feats, _ = _prepared()
    out = ev.label_shuffle(t, ev.make_model, [*feats, "snow"])
    assert out["skill"].mean() > 0.5  # the check would say SUSPECT


def test_feature_shuffle_costs_skill_for_an_input_that_matters():
    t, feats, st = _prepared()
    noise = np.random.default_rng(0).normal(0, 0.1, len(t))
    t = t.assign(mm_mean=t["snow"] * 2.0 + noise)  # an input that truly carries the answer
    groups = {"multi-model inputs": MM_FEATURES}
    out = ev.feature_shuffle(t, ev.make_model, feats, groups).set_index("scrambled")
    assert out.loc["multi-model inputs", "drop"] > ev.DROP_NEEDED
    assert out.loc["(nothing)", "drop"] == 0


def test_learning_curve_has_four_points_and_runs():
    t, feats, _ = _prepared()
    c = ev.learning_curve(t, ev.make_model, feats, seeds=(0,))
    assert c["share_of_history"].tolist() == ["25%", "50%", "75%", "100%"]
    assert c["skill"].notna().all()


def test_verdicts_and_report_render():
    t, feats, st = _prepared()
    gap = ev.generalization_gap(t, ev.make_model, feats)
    walk = ev.walk_forward(t, ev.make_model, feats)
    shuf = ev.label_shuffle(t, ev.make_model, feats)
    fs = ev.feature_shuffle(t, ev.make_model, feats, {"multi-model inputs": MM_FEATURES})
    cur = ev.learning_curve(t, ev.make_model, feats, seeds=(0,))
    v = ev.verdicts(gap, walk, shuf, fs, cur, True)
    assert v["Label-shuffle test"][0] == "PASS" and v["Train vs test gap"][0] == "PASS"
    md = ev.render({"1. Gap": gap}, v, len(t), [2024, 2025, 2026], True)
    assert "# Overfitting checks" in md and "| check | result | detail |" in md and "clean test" in md


def test_main_runs_end_to_end_and_writes_the_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ev, "build_table", lambda multimodel=False: _with_mm(_synthetic_table()))
    monkeypatch.setattr(ev, "multimodel_available", lambda: True)
    monkeypatch.setattr(ev, "REPORT", tmp_path / "docs" / "EVALS.md")
    ev.main()
    out = capsys.readouterr().out
    assert "Summary:" in out and "Label-shuffle test" in out
    md = (tmp_path / "docs" / "EVALS.md").read_text()
    assert "## 5. Learning curve" in md and "PASS" in md
