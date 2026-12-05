"""Rebuild the consolidated report from the archived evidence files."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from report.figures import architecture, weekly
from src import config

REP = config.REPORT_DIR


def build(student_id, student_name, repo_url, out_path: Path):
    def read(name):
        return json.loads((REP / name).read_text())

    meta = json.loads(config.METADATA_PATH.read_text())
    exp = read("experiments.json")
    metrics = read("metrics_test.json")
    champ = metrics[meta["champion"]]
    rule = metrics["Heuristic rule"]
    serial = read("benchmark_api.json")
    batch = read("benchmark_batch.json")["end_to_end_cli"]
    loads = read("concurrent.json")
    ci = exp["ci"]
    cal = exp["calibration"]
    story = []
    width = 482

    def para(s, sz=11, leading=15, color="#183347", font="Helvetica"):
        return Paragraph(
            str(s),
            ParagraphStyle(
                "p",
                fontName=font,
                fontSize=sz,
                leading=leading,
                textColor=colors.HexColor(color),
            ),
        )

    def p(s):
        story.extend([para(s), Spacer(1, 8)])

    def h(s):
        story.extend([para(s, 14, 19, "#006d64", "Helvetica-Bold"), Spacer(1, 5)])

    def page(tag, title):
        if story:
            story.append(PageBreak())
        if tag:
            story.extend(
                [para(tag.upper(), 9, 12, "#007568", "Helvetica-Bold"), Spacer(1, 8)]
            )
        story.extend([para(title, 26, 31, "#153449", "Helvetica-Bold"), Spacer(1, 13)])

    def table(head, rows, parts):
        cells = [
            [
                para(
                    c,
                    9,
                    12,
                    "#ffffff" if i == 0 else "#183347",
                    "Helvetica-Bold" if i == 0 else "Helvetica",
                )
                for c in row
            ]
            for i, row in enumerate([head, *rows])
        ]
        tab = Table(
            cells,
            colWidths=[width * x / sum(parts) for x in parts],
            hAlign="LEFT",
            repeatRows=1,
        )
        tab.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174756")),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#eef5f4")],
                    ),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.extend([tab, Spacer(1, 9)])

    def img(path, w, hgt):
        story.extend([Image(str(path), width=w, height=hgt), Spacer(1, 5)])

    link = f'<link href="{escape(repo_url)}" color="#006c80"><u>{escape(repo_url)}</u></link>'
    figs = REP / "figures"
    figs.mkdir(exist_ok=True)
    architecture(figs / "architecture.png")
    weekly(figs / "weekly_fraud.png", exp["weeks"])
    page("", "Design &amp; Build a Mini Production ML System")
    h("Financial transaction fraud detection")
    p(
        f"{escape(student_name)}  |  {escape(student_id)}  |  Machine Learning Model Engineering"
    )
    p(link)
    h("Executive summary")
    p(
        f"The system sends high-risk payments to verification. In 50,579 held-out simulated transactions, the model caught 88 of 276 frauds and flagged 390 genuine payments. At assumed costs of 150 units per missed fraud and 15 per false alert, loss fell from 818.52 to {champ['expected_cost_per_1000_txn']:.2f} units per 1,000 transactions."
    )
    p(
        f"One local worker completed 1,000 sequential requests with p95 of {serial['latency_ms']['p95']:.1f} ms. With 50 concurrent clients, p95 reached {loads[-1]['p95']:,.0f} ms. The current worker cannot meet the 100 ms target across these loads."
    )
    h("Key decisions")
    table(
        ["Decision", "Reason"],
        [
            [
                "Use time-ordered partitions",
                "At authorisation, only earlier transactions can inform a decision.",
            ],
            [
                "Choose thresholds by validation cost",
                "A missed fraud carries ten times the assumed cost of a false alert.",
            ],
            [
                "Keep the validation-selected release",
                "Later calibration and imbalance experiments are challenger evidence for a future release.",
            ],
        ],
        [1, 1.8],
    )
    h("Contents")
    p(
        "1. Problem and data · p. 2<br/>2. Leakage audit and model selection · p. 3<br/>3. Cost, calibration and interpretation · pp. 4–5<br/>4. Production system and API contract · p. 6<br/>5. Load, drift and reliability · pp. 7–8<br/>6. Repository and reproduction · p. 9"
    )
    page("01 / Problem and data", "What can be known at authorisation?")
    p(
        "For transaction t, x(t) contains the amount, merchant category, channel, international and new-device flags, account age and timestamp. H(t) contains same-card transactions strictly earlier than t. The target y(t) is a binary fraud outcome. A live system would learn this from matured chargebacks; the generator supplies the experimental label."
    )
    h("Decision rule")
    p(
        "The model returns risk score s(t) = f(x(t), H(t)). Send a payment to verification when s(t) ≥ τ. Choose τ on validation to minimise 1,000 × [150 FN(τ) + 15 FP(τ)] / N over 2,001 quantile grid points. N is the number of validation transactions. The score is the class-weighted logistic output."
    )
    h("Why use a simulator?")
    p(
        "The experiment needs card identifiers, event order and repeat activity to test velocity features, cold starts and controlled shifts. A seeded generator makes those conditions replayable without exposing customer records. Its fraud mechanism uses some of the same signals the model learns. Results therefore establish engineering behaviour on this feed. A bank would need an independent, labelled transaction feed before estimating deployment performance."
    )
    table(
        ["Partition", "Forecast-time order", "Payments", "Frauds", "Fraud rate"],
        [
            [
                s["partition"].title(),
                s["dates"],
                f"{s['rows']:,}",
                s["frauds"],
                f"{100 * s['frauds'] / s['rows']:.3f}%",
            ]
            for s in meta["splits"]
        ],
        [0.9, 1.9, 1, 0.8, 0.9],
    )
    img(figs / "weekly_fraud.png", 440, 112)
    p(
        "Each point uses that week's actual denominator. A random stratified split would mix later events into training and conceal time variation. Repeated cards can cross partitions because the serving task includes returning customers."
    )
    page("02 / Leakage and model development", "From raw payments to a ranked queue")
    table(
        ["Risk", "Where", "Safeguard", "Evidence in tests/test_pipeline.py"],
        [
            [
                "Future spending",
                "Velocity windows",
                "Use only earlier events for that card.",
                "test_future_rows_do_not_change_past_features",
            ],
            [
                "Equal timestamps",
                "Simultaneous events",
                "Exclude all same-time observations.",
                "test_equal_timestamps_cannot_see_each_other",
            ],
            [
                "Time overlap",
                "Dataset partition",
                "Assert the maximum timestamp precedes the next partition.",
                "test_temporal_split_has_no_time_overlap",
            ],
            [
                "Preprocessing leakage",
                "Imputer and scaler",
                "Fit the transformation on training rows only.",
                "test_preprocessor_fitted_on_train_only",
            ],
            [
                "Unknown merchants",
                "Serving encoder",
                "Ignore unseen categories during one-hot encoding.",
                "test_unseen_category_encodes_all_zero",
            ],
        ],
        [0.9, 1, 1.6, 2],
    )
    p(
        "Past counts over 1 h and 24 h identify bursts. A 30-day mean supplies the amount comparison, while time since the last payment distinguishes rapid reuse. Training computes these from the ordered feed. The API expects the upstream payment system to supply the history fields at the event time."
    )
    h("Selection and imbalance ablation")
    p(
        "Numeric fields use training medians, missing indicators and scaling. Categorical fields use constant imputation and one-hot encoding. Two class-balanced candidates competed on validation average precision (AP): logistic regression scored 0.2162; the best of eight histogram boosting settings scored 0.1801."
    )
    table(
        ["Logistic training treatment", "Validation AP"],
        [[k, f"{v:.4f}"] for k, v in exp["ablation"].items()],
        [2, 1],
    )
    p(
        "The unweighted model ranked best in this follow-up. The weighted release therefore has no demonstrated ranking advantage over the unweighted challenger. The original release and threshold remain frozen for the reported test. A future promotion needs a new forward window and its own cost comparison."
    )
    page("03 / Held-out evaluation", "How much does the decision cost?")
    table(
        ["Scorer", "AP", "ROC AUC", "Precision", "Recall", "Cost / 1k"],
        [
            [
                n,
                f"{r['pr_auc']:.4f}",
                f"{r['roc_auc']:.3f}",
                f"{r['precision']:.3f}",
                f"{r['recall']:.3f}",
                f"{r['expected_cost_per_1000_txn']:.2f}",
            ]
            for n, r in zip(
                ["Constant prior", "Heuristic", "Weighted logistic", "Boosted trees"],
                metrics.values(),
            )
        ],
        [1.6, 0.8, 1, 1, 1, 1.1],
    )
    p(
        "At τ = 0.927654, the champion produced 88 true positives, 390 false positives, 188 false negatives and 49,913 true negatives. Macro F1 was 0.614. Recall at precision ≥ 0.50 reached 0.130 on the test ranking curve. The deployed cost-based policy instead achieved 0.184 precision."
    )
    table(
        [
            "Miss : false alert",
            "Validation cut-off",
            "Test FP",
            "Test FN",
            "Test cost / 1k",
        ],
        [
            [f"{r}:1", f"{t:.4f}", fp, fn, f"{c:,.2f}"]
            for r, t, fp, fn, c in exp["cost"]
        ],
        [1.2, 1.25, 1, 1, 1.3],
    )
    p(
        "Each row fixes false-alert cost at 15, retunes the cut-off on validation, then prices the untouched test decisions at that ratio. Raising the ratio from 5 to 50 saves 93 additional frauds but adds 1,870 false alerts. Costs across rows use different prices."
    )
    h("Uncertainty")
    p(
        f"Using 1,000 seeded bootstrap samples of whole test days, the 95% percentile interval for AP was {ci[0][0]:.3f}–{ci[0][1]:.3f}, and for recall it was {ci[1][0]:.1%}–{ci[1][1]:.1%}. The operating threshold stays fixed. Blocks preserve dependence within each day; the 30-day test cannot establish uncertainty across seasons."
    )
    img(REP / "pr_curves_test.png", 263, 188)
    page(
        "03 / Calibration and interpretation", "Can the score be read as a probability?"
    )
    p(
        "Class weighting changes the scale of the logistic output. A separate Platt model fits fraud labels against the champion's raw decision function on validation. The original test was used only for the comparison. The online decision retains its original score and cut-off."
    )
    table(
        ["Test Brier score (lower is better)", "Value"],
        [
            ["Constant prior", f"{metrics['Prior (dummy)']['brier']:.6f}"],
            ["Weighted raw score", f"{cal['raw']:.6f}"],
            ["Validation-fitted Platt mapping", f"{cal['platt']:.6f}"],
        ],
        [2, 1],
    )
    img(REP / "reliability.png", 320, 198)
    p(
        "Each dot represents one equal-count test bin. The dashed diagonal indicates agreement between mean predicted value and observed fraud fraction. The monotone mapping improves probability quality while preserving rank order."
    )
    h("What moved the score?")
    table(
        ["Merchant indicator", "Coefficient", "Merchant indicator", "Coefficient"],
        [
            [
                exp["coef"][i][0].removeprefix("merchant_category_"),
                f"{exp['coef'][i][1]:+.3f}",
                exp["coef"][i + 3][0].removeprefix("merchant_category_"),
                f"{exp['coef'][i + 3][1]:+.3f}",
            ]
            for i in range(3)
        ],
        [1.4, 1, 1.4, 1],
    )
    p(
        "These are the six largest absolute fitted coefficients. Holding other inputs fixed, switching the merchant category from grocery to online gaming adds about 1.61 to the model's log-odds score. The generator assigns risk by merchant type, so this pattern has a known simulation origin."
    )
    page("04 / Serving", "One scoring implementation, two interfaces")
    img(figs / "architecture.png", width, 140)
    p(
        "Training exports the preprocessing pipeline, fitted estimator, threshold and metadata. Both serving paths load the versioned files and call the same scorer. CSV inputs use the API's Pydantic schema and preserve row-level validation errors."
    )
    table(
        ["Contract", "Fields and behaviour"],
        [
            [
                "Required request",
                "transaction_id, timestamp, customer_id, amount, channel, is_international, device_new, txn_count_1h and txn_count_24h.",
            ],
            [
                "Optional request",
                "merchant_category, account_age_days, amount_mean_30d and seconds_since_last_txn. Missing history is handled during preprocessing.",
            ],
            [
                "Prediction response",
                "transaction_id, risk_score, fraud_flag, decision, threshold, scorer, model_version and warnings. Clients should use decision to route a payment.",
            ],
            [
                "Endpoints",
                "GET /health and /metrics; POST /predict for one payment, /predict_batch for up to 1,000 records. Interactive contract at /docs.",
            ],
        ],
        [1, 3],
    )
    table(
        ["HTTP", "Condition", "Caller action"],
        [
            [
                "200",
                "Model scored successfully.",
                "Use decision and retain the model version.",
            ],
            [
                "200",
                "Model failed; heuristic or prior answered.",
                "Record scorer. A prior fallback always requests manual review.",
            ],
            [
                "422",
                "Malformed input, invalid range or extra field.",
                "Correct the named field before retrying.",
            ],
            [
                "503",
                "Unexpected server exception escaped the scoring path.",
                "Retry according to the caller policy and alert on sustained errors.",
            ],
        ],
        [0.65, 2, 2],
    )
    p(
        "The robustness suite exercises missing fields, unknown merchants, outliers, malformed input, model outage and rule outage. In batch mode, valid rows can score alongside invalid rows; an invalid record in the online batch rejects that request."
    )
    page("05 / Production evaluation", "When does the service miss its target?")
    a = serial["latency_ms"]
    table(
        ["Clients", "Timed calls", "p50 ms", "p95 ms", "p99 ms", "Success/s", "Errors"],
        [
            [
                1,
                serial["requests"],
                a["p50"],
                a["p95"],
                a["p99"],
                serial["throughput_rps"],
                serial["errors"],
            ],
            *[
                [
                    r["clients"],
                    r["requests"],
                    f"{r['p50']:.1f}",
                    f"{r['p95']:.1f}",
                    f"{r['p99']:.1f}",
                    f"{r['successful_rps']:.1f}",
                    r["errors"],
                ]
                for r in loads
            ],
        ],
        [1, 1.25, 1, 1, 1, 1.15, 0.8],
    )
    p(
        "Local HTTP, one Uvicorn worker. The sequential run uses 50 warm-ups. Concurrent runs use the same 500 held-out payloads, one warm-up per client and independent closed-loop senders. Percentiles include waiting, HTTP, validation and inference. These are host-specific measurements under shared machine load."
    )
    p(
        f"At 25 clients throughput was {loads[1]['successful_rps']:.1f} successful requests/s. At 50 it was {loads[2]['successful_rps']:.1f}, while p95 nearly doubled. Additional clients increased queueing. The 100 ms round-trip target held only for the measured single-client case. More replicas need a separate load test."
    )
    p(
        f"The batch CLI processed {batch['scored']:,} records in {batch['elapsed_seconds']:.3f} s ({batch['records_per_second']:,.0f}/s), including CSV I/O and schema validation. Its nightly use case amortises model work across many payments."
    )
    h("Cost of service degradation")
    p(
        f"The rule fallback had AP {rule['pr_auc']:.4f} and cost {rule['expected_cost_per_1000_txn']:.2f} per 1,000 payments against {champ['pr_auc']:.4f} and {champ['expected_cost_per_1000_txn']:.2f} for the model. This adds {rule['expected_cost_per_1000_txn'] - champ['expected_cost_per_1000_txn']:.2f} assumed loss units per 1,000. The prior fallback sends all transactions for review; that operational decision differs from the constant-prior evaluation baseline."
    )
    table(
        ["Signal", "Initial threshold", "Response"],
        [
            [
                "Service",
                "p95 >100 ms for 10 min; 5xx >1% for 5 min",
                "Page on-call; inspect worker saturation and deployment.",
            ],
            [
                "Fallback / data quality",
                "Fallback share >5%; invalid rows >1%",
                "Check artifacts, schema and upstream data.",
            ],
            [
                "Mature labels",
                "Weekly AP down >10% relative to validation",
                "Review fraud mix and cost; forward-test a challenger before promotion.",
            ],
        ],
        [1, 1.5, 2],
    )
    page("05 / Monitoring experiments", "Can monitoring detect a known change?")
    table(
        ["Change applied", "Measure", "Control", "Injected", "Status"],
        [
            [
                exp["injections"][i][0],
                "Age-share Δ" if i == 4 else "PSI",
                f"{exp['injections'][i][2]:.4f}",
                f"{exp['injections'][i + 1][2]:.4f}",
                exp["injections"][i + 1][3],
            ]
            for i in (0, 2, 4)
        ],
        [1.55, 1, 0.9, 0.9, 0.9],
    )
    p(
        "Each scenario changes one feature family in a copy of the test data. Amounts rise 50%; a seeded 30% of merchants become gift-card merchants; recorded ages drop by 365 days with a zero floor. PSI compares the injected distribution with the training reference. Warning starts at 0.10 and alert at 0.25. A KS effect ≥0.05 with p <0.01 can also trigger an alert, which explains the amount result."
    )
    p(
        "Age monitoring now uses the transaction share from known-age accounts under 90 days. An absolute change of 2 percentage points warns and 5 points alerts. Monitor missing ages separately. Even this share depends on the rate at which new accounts enter the feed."
    )
    h("Concept drift with unchanged inputs")
    table(
        ["Test day range", "Frauds", "Original AP", "Changed-label AP"],
        [
            [f"{d}–{min(d + 6, 30)}", n, f"{a:.3f}", f"{b:.3f}"]
            for d, _, n, a, b in exp["concept"]
        ],
        [1.4, 0.8, 1.2, 1.3],
    )
    p(
        "From test day 15, half the positive labels in each block move to previously genuine grocery payments. Features, predictions and prevalence stay fixed. The paired AP decline measures the model's sensitivity to a new fraud pattern. The final two-day block has only 17 frauds. This is a simulated intervention, not a claim about historical market behaviour."
    )
    p(
        "For live monitoring, join matured outcomes to stored transaction IDs and model versions. Review repeated feature alerts on two daily windows. Check label maturity and revisions before retraining. Keep the prior artifact for rollback and obtain operational review before promoting a challenger."
    )
    page("06 / Repository and reproduction", "Reproduce the evidence")
    p(link)
    p(
        "Python 3.12.16 on Linux. Run from the repository root. The training data is generated locally with seed 42. README.md gives the environment setup and a sample request. The reference run contains 303,938 synthetic transactions from 5,000 possible cards over 180 days."
    )
    table(
        ["Purpose", "Command"],
        [
            ["Install", "python -m pip install -r requirements.lock"],
            ["Generate and train", "make data train"],
            [
                "Experiment and evaluate",
                "python -m src.experiments<br/>make evaluate robustness",
            ],
            ["Validate", "ruff check .<br/>make test"],
            ["Serve (first terminal)", "make serve"],
            [
                "Benchmark (second terminal)",
                "make benchmark<br/>python -m serving.load_test",
            ],
            ["Build report", "make report"],
        ],
        [1, 2.1],
    )
    h("Where to look")
    p(
        "src/ contains the generator, leakage safeguards, training code and statistical experiments. serving/ contains request models, the shared scorer, API, CSV driver and load tests. artifacts/ holds the fitted pipeline, models and training reference. reports/ holds raw metrics, calibration parameters, stress-test results and figures."
    )
    h("Scope and limitations")
    p(
        "Cost units are assumptions; real losses vary with transaction value and customer friction. Card-history availability and label-delay behaviour are simplified. The confidence intervals condition on this simulator and fitted release. A prospective evaluation with real transactions, measured intervention costs and a representative deployment is necessary before financial use."
    )

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#46616d"))
        canvas.drawString(
            52,
            30,
            f"{student_name}  /  {student_id}     •     Machine Learning Model Engineering",
        )
        canvas.drawRightString(A4[0] - 52, 30, str(doc.page))

    SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=50,
        rightMargin=50,
        topMargin=45,
        bottomMargin=48,
        author=student_name,
        title="Design & Build a Mini Production ML System",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the assignment PDF report")
    p.add_argument("--student-id", default="2025em1200069")
    p.add_argument("--student-name", default="Tanu Kumari")
    p.add_argument(
        "--repo-url", default="https://github.com/Un80/fraud-detection-ml-system"
    )
    args = p.parse_args(argv)
    out = (
        REP
        / f"MLME_Assignment_{args.student_id}_{'_'.join(args.student_name.split())}.pdf"
    )
    build(args.student_id, args.student_name, args.repo_url, out)
    print(f"Report written: {out}")


if __name__ == "__main__":
    main()
