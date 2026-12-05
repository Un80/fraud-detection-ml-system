"""Reproduce validation ablations, held-out uncertainty and controlled drift scenarios."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from src import config
from src.data_pipeline import load_transactions, temporal_split, xy
from src.evaluate import select_threshold_cost
from src.monitoring import build_reference_stats, drift_report, save_reference


def bootstrap(days, y, score, threshold):
    """Resample entire days to retain within-day dependence and transaction volume."""
    rng = np.random.default_rng(913)
    blocks = [np.flatnonzero(days == d) for d in np.unique(days)]
    values = []
    for _ in range(1000):
        idx = np.concatenate(
            [blocks[k] for k in rng.integers(len(blocks), size=len(blocks))]
        )
        positives = y[idx].sum()
        if positives:
            values.append(
                [
                    average_precision_score(y[idx], score[idx]),
                    ((score[idx] >= threshold) & (y[idx] == 1)).sum() / positives,
                ]
            )
    return np.percentile(values, [2.5, 97.5], axis=0).T.tolist()


def calibration(model, xv, yv, xt, yt):
    # Fit on validation only. This diagnostic mapping is never used to choose the deployed decision.
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(
        model.decision_function(xv)[:, None], yv
    )
    raw = model.predict_proba(xt)[:, 1]
    calibrated = cal.predict_proba(model.decision_function(xt)[:, None])[:, 1]
    fig, ax = plt.subplots(figsize=(5, 3.1), layout="constrained")
    for name, scores in [("Weighted model", raw), ("Platt", calibrated)]:
        bins = np.array_split(np.argsort(scores), 10)
        ax.plot(
            [scores[b].mean() for b in bins],
            [yt[b].mean() for b in bins],
            "o-",
            label=name,
            ms=3,
        )
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.set(
        xlabel="Mean predicted value",
        ylabel="Observed fraud fraction",
        xscale="symlog",
        yscale="symlog",
    )
    ax.set_xscale("symlog", linthresh=0.001)
    ax.set_yscale("symlog", linthresh=0.001)
    ax.legend(fontsize=8)
    fig.savefig(config.REPORT_DIR / "reliability.png", dpi=140)
    plt.close(fig)
    return {
        "raw": brier_score_loss(yt, raw),
        "platt": brier_score_loss(yt, calibrated),
        "slope": float(cal.coef_[0, 0]),
        "intercept": float(cal.intercept_[0]),
    }


def main():
    train, valid, test = temporal_split(load_transactions())
    prep = joblib.load(config.PIPELINE_PATH)
    model = joblib.load(config.MODEL_PATH)
    x, y = xy(train, prep)
    xv, yv = xy(valid, prep)
    xt, yt = xy(test, prep)
    sv, st = model.predict_proba(xv)[:, 1], model.predict_proba(xt)[:, 1]
    threshold = json.loads(config.METADATA_PATH.read_text())["decision_threshold"]
    out = {"cost": [], "ablation": {}, "weeks": [], "injections": [], "concept": []}
    for ratio in (5, 10, 20, 50):
        cut = select_threshold_cost(yv, sv, 15 * ratio, 15)["threshold"]
        pred = st >= cut
        fp, fn = int((pred & (yt == 0)).sum()), int((~pred & (yt == 1)).sum())
        out["cost"].append(
            [ratio, cut, fp, fn, (15 * fp + 15 * ratio * fn) * 1000 / len(yt)]
        )
    rng = np.random.default_rng(42)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    idx = np.r_[pos, rng.choice(neg, len(pos) * 10, replace=False)]
    for label, ix, weight in [
        ("Unweighted", np.arange(len(y)), None),
        ("Balanced", np.arange(len(y)), "balanced"),
        ("10 genuine per fraud", idx, None),
    ]:
        m = LogisticRegression(class_weight=weight, max_iter=3000, random_state=42).fit(
            x[ix], y[ix]
        )
        out["ablation"][label] = average_precision_score(yv, m.predict_proba(xv)[:, 1])
    out["calibration"] = calibration(model, xv, yv, xt, yt)
    out["ci"] = bootstrap(test.timestamp.dt.date.to_numpy(), yt, st, threshold)
    coef = model.coef_[0]
    out["coef"] = [
        [str(prep.get_feature_names_out()[i]), float(coef[i])]
        for i in np.argsort(abs(coef))[-6:][::-1]
    ]
    combined = pd.concat([train, valid, test])
    week = (
        (
            combined.timestamp.dt.normalize() - combined.timestamp.min().normalize()
        ).dt.days
        // 7
    ) + 1
    for w, g in combined.groupby(week):
        out["weeks"].append(
            [int(w), len(g), int(g.is_fraud.sum()), float(g.is_fraud.mean())]
        )
    reference = build_reference_stats(train)
    save_reference(reference, config.REFERENCE_STATS_PATH)
    for name, field in [
        ("Amount x1.5", "amount"),
        ("Gift-card mix", "merchant_category"),
        ("Younger accounts", "new_account_share"),
    ]:
        altered = test.copy()
        if field == "amount":
            altered["amount"] *= 1.5
        elif field == "merchant_category":
            altered.loc[altered.sample(frac=0.30, random_state=42).index, field] = (
                "gift_cards"
            )
        else:
            altered["account_age_days"] = (altered.account_age_days - 365).clip(lower=0)
        for state, rows in [("control", test), ("injected", altered)]:
            rec = drift_report(reference, rows).set_index("feature").loc[field]
            v = (
                rec.current_share - rec.reference_share
                if field == "new_account_share"
                else rec.psi
            )
            out["injections"].append([name, state, float(v), rec.status])
    # Move half the positive labels onto previously legitimate grocery payments. Keep X and prevalence fixed.
    for w in range(0, 30, 7):
        days = (
            test.timestamp.dt.normalize() - test.timestamp.min().normalize()
        ).dt.days
        mask = days.between(w, w + 6).to_numpy()
        labels = yt[mask].copy()
        original = average_precision_score(labels, st[mask])
        if w >= 14:
            victims = np.flatnonzero(labels == 1)
            targets = np.flatnonzero(
                (labels == 0)
                & test.loc[mask, "merchant_category"].eq("grocery").to_numpy()
            )
            n = min(len(victims) // 2, len(targets))
            labels[rng.choice(victims, n, replace=False)] = 0
            labels[rng.choice(targets, n, replace=False)] = 1
        out["concept"].append(
            [
                w + 1,
                len(labels),
                int(labels.sum()),
                original,
                average_precision_score(labels, st[mask]),
            ]
        )
    (config.REPORT_DIR / "experiments.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
