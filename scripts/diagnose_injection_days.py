"""Reproduce im_v2_r3 day diagnostics and compare exploratory batch-review rules.

Reads local ProBayes v2 and the public benchmark. Prints aggregates only.
No model, release, web history or workflow run is written.
"""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml_workflow"))

from src.columns import candidate_columns, resolve_columns
from src.config import load_config
from src.data import file_sha256, load_dataset
from src.design import rank_fdr_candidates
from src.evaluate import build_pipeline, fit_predict, threshold_metrics
from src.groups import group_parts, make_groups
from src.quality import select_features

PRESSURE, STROKE = "DXP_HoldingPressure1", "CALC_InjectionStroke"
CUSHION = "QUA_CushionVolume"
MODEL = "logistic_regression"


def development_rows(df, cfg):
    """Match stages/split.py. Holdout labels are used only to reconstruct the original split."""
    groups = make_groups(df, cfg)
    strata = df[cfg.target].groupby(groups).mean().ge(0.5).astype(int)
    _, held = train_test_split(strata.index.to_numpy(), test_size=cfg.experiment["split"]["holdout_size"],
                               stratify=strata, random_state=cfg.seed)
    return df.loc[~groups.isin(held)]


def counts(y, scores, cutoff):
    result = threshold_metrics(y, scores, cutoff)
    return {key: result[key] for key in ("TP", "FN", "FP", "TN")}


def reproduce(train, test, cfg, benchmark, published):
    """Retrospective only: the historical threshold used CV over all development days."""
    exp = cfg.experiment
    model = exp["model"]
    indicators = exp["features"]["missing_indicators"]
    y = train[cfg.target].astype(int)
    candidates = candidate_columns(resolve_columns(train, cfg))
    kept = select_features(train[candidates], exp["features"])[0]
    ranking = rank_fdr_candidates(train[kept], y, exp["filter"]["fdr_alpha"], indicators)[0]
    features = ranking.feature.tolist()[:benchmark["feature_count"]]
    scores, _, _ = fit_predict(MODEL, model["params"][MODEL], train, y, test, features,
                               indicators, cfg.seed, model["calibration"])
    cutoff = benchmark["alert_threshold"]
    truth = test[cfg.target].astype(int)
    stat = counts(truth, scores, cutoff)
    if len(test) != published["count"] or any(stat[k] != published[k.lower()] for k in ("TP", "FN", "FP")):
        raise ValueError("실험일별 수치가 기존 보고서와 다릅니다. 입력 파일과 환경을 확인하세요.")
    result = {"features": features, **stat}
    if stat["FN"]:
        for label, mask in (("missed", scores < cutoff), ("detected", scores >= cutoff)):
            subset = mask & truth.eq(1).to_numpy()
            part = test.loc[subset]
            result[label] = {
                "groups": int(make_groups(part, cfg).nunique()),
                "score_median": round(float(np.median(scores[subset])), 4),
                "pressure_median": round(float(part[PRESSURE].median()), 3),
                "cushion_median": round(float(part[CUSHION].median()), 3),
            }
    return result


def compare_batch_rules(train, test, cfg):
    """Fit on two days only. Use unlabeled scores across the completed test batch for ranking."""
    model = cfg.experiment["model"]
    y = train[cfg.target].astype(int)
    inputs = [PRESSURE, STROKE]
    groups = make_groups(train, cfg)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=cfg.seed)
    folds = list(splitter.split(train, y, groups))
    for fit, cal in folds:
        if set(groups.iloc[fit]) & set(groups.iloc[cal]) or min(y.iloc[fit].nunique(), y.iloc[cal].nunique()) < 2:
            raise ValueError("확률 보정 분할의 실험 그룹 및 라벨 구성을 확인하세요.")
    estimator = build_pipeline(MODEL, model["params"][MODEL], y, cfg.seed,
                               cfg.experiment["features"]["missing_indicators"], model["calibration"])
    estimator.set_params(cv=folds)
    estimator.fit(train[inputs], y)
    scores = estimator.predict_proba(test[inputs])[:, 1]
    # Include all ties. 0.5 is the comparison rule, not the web application's cutoff.
    cuts = {"default": 0.5}
    for pct in (10, 25, 50):
        size = int(np.ceil(len(scores) * pct / 100))
        cuts[f"plus_top_{pct}"] = min(0.5, np.partition(scores, -size)[-size])
    truth = test[cfg.target].astype(int)
    return {key: counts(truth, scores, value) for key, value in cuts.items()}


def main():
    cfg = load_config()
    benchmark = json.loads((ROOT / "준비패키지/release/benchmark_public.json").read_text(encoding="utf-8"))
    if (benchmark["version"] != "probayes-im-v2-im_v2_r3" or benchmark["model_key"] != MODEL
            or cfg.seed != benchmark["seed"] or cfg.experiment["split"]["strategy"] != "group"):
        raise ValueError("이 진단은 im_v2_r3의 설정과 그룹 분할 전용입니다.")
    if not cfg.data_path.is_file() or file_sha256(cfg.data_path) != benchmark["data_sha256"]:
        raise ValueError("ml_workflow/data/README.md에 기재된 ProBayes v2 원본이 필요합니다.")
    df, _ = load_dataset(cfg)
    dev = development_rows(df, cfg)
    date_key = benchmark["leave_one_out_by"]
    days = group_parts(dev, cfg)[date_key]
    all_days = set(group_parts(df, cfg)[date_key])
    published = {r["held_out"]: r for r in benchmark["leave_one_out"] if r["model"] == MODEL}
    if set(days) != set(published) or len(dev) != benchmark["split"]["dev_rows"]:
        raise ValueError("원래 개발 분할을 재현하지 못했습니다.")
    report = {"source_rows": len(df), "dev_rows": len(dev), "days_outside_dev": sorted(all_days - set(days)),
              "old_cutoff": benchmark["alert_threshold"], "days": {}}
    for day in sorted(published):
        train, test = dev.loc[days != day], dev.loc[days == day]
        report["days"][day] = {
            "parts": len(test), "material": sorted(test.MET_MaterialName.unique().tolist()),
            "stroke_missing": int(test[STROKE].isna().sum()),
            "pressure_median_bar": round(float(test[PRESSURE].median()), 2),
            "pressure_below_train_min": int((test[PRESSURE] < train[PRESSURE].min()).sum()),
            "pressure_above_train_max": int((test[PRESSURE] > train[PRESSURE].max()).sum()),
            "historical": reproduce(train, test, cfg, benchmark, published[day]),
            "exploration": compare_batch_rules(train, test, cfg),
        }
    report["exploration_totals"] = {}
    for rule in ("default", "plus_top_10", "plus_top_25", "plus_top_50"):
        totals = {key: sum(d["exploration"][rule][key] for d in report["days"].values())
                  for key in ("TP", "FN", "FP", "TN")}
        report["exploration_totals"][rule] = {**totals, "review_count": totals["TP"] + totals["FP"]}
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
