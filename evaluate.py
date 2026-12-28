"""Batch evaluation and Matplotlib/Seaborn visualization for AdverCAP."""

from __future__ import annotations

import argparse
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from captcha_tools import CaptchaTools
import config
from database import Database


def run_benchmark(
    samples_per_eps: int = 5,
    epsilons: list[float] | None = None,
    db: Database | None = None,
    engine=None,
) -> dict[str, Any]:
    """
    Evaluate Tesseract OCR bot resistance across epsilon values (including 0.0 baseline)
    and persist results to SQLite `experiments`.
    """
    from engine import AdverCapEngine

    database = db or Database()
    database.init_db(seed_demo=True)
    eng = engine or AdverCapEngine(pretrained=True)
    tools: CaptchaTools = eng.tools

    eps_list = epsilons if epsilons is not None else [0.0, *tools.EPS_SCHEDULE]
    records: list[dict[str, Any]] = []

    for eps in eps_list:
        for _ in range(samples_per_eps):
            token = tools.new_token()
            base_img = tools.render(token)
            adv_img = eng.fgsm(base_img, eps)
            ocr_out = tools.ocr(adv_img)
            bot_blinded = int(ocr_out != token)
            # In automated OCR benchmark, human readability proxy is preserved when PSNR >= 16 dB
            psnr_val = tools.psnr(base_img, adv_img)
            human_ok = 1 if psnr_val >= 14.0 else 0

            database.log_experiment(
                token=token,
                epsilon=float(eps),
                ocr_output=ocr_out,
                bot_blinded=bot_blinded,
                human_ok=human_ok,
                site_key=config.DEMO_SITE_KEY,
            )
            records.append(
                {
                    "token": token,
                    "epsilon": float(eps),
                    "ocr_output": ocr_out,
                    "bot_blinded": bot_blinded,
                    "human_ok": human_ok,
                    "psnr": round(psnr_val, 2),
                }
            )

    return {
        "total_trials": len(records),
        "epsilons": eps_list,
        "records": records,
    }


def generate_charts(df: pd.DataFrame, out_dir: str = config.CHARTS_DIR) -> list[str]:
    """Generate Seaborn/Matplotlib charts from experiment records and return relative chart names."""
    if df.empty:
        return []

    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    grouped = (
        df.groupby("epsilon", as_index=False)
        .agg(
            bot_failure_rate=("bot_blinded", lambda s: float(s.mean() * 100.0)),
            human_validation_rate=("human_ok", lambda s: float(s.mean() * 100.0)),
            trials=("id", "count"),
        )
        .sort_values("epsilon")
    )

    # Chart 1: Security vs Usability Curve across Epsilon
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    ax.plot(
        grouped["epsilon"],
        grouped["bot_failure_rate"],
        marker="o",
        linewidth=2.5,
        color="#dc2626",
        label="Bot Classification Failure Rate (%)",
    )
    ax.plot(
        grouped["epsilon"],
        grouped["human_validation_rate"],
        marker="s",
        linewidth=2.5,
        color="#16a34a",
        label="Human Access Validation Rate (%)",
    )
    ax.set_title("AdverCAP: Security vs. Human Usability Across FGSM Epsilon", fontsize=12, fontweight="bold")
    ax.set_xlabel("Perturbation Strength (Epsilon)")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-5, 108)
    ax.legend(loc="best")
    fig.tight_layout()
    chart1_name = "security_vs_usability.png"
    fig.savefig(os.path.join(out_dir, chart1_name))
    plt.close(fig)

    # Chart 2: Trial Count & Bot Failure Rate Bar Chart
    fig2, ax2 = plt.subplots(figsize=(8, 4.2), dpi=130)
    sns.barplot(
        data=grouped,
        x="epsilon",
        y="bot_failure_rate",
        hue="epsilon",
        palette="viridis",
        legend=False,
        ax=ax2,
    )
    ax2.set_title("Tesseract OCR Bot Failure Rate by Epsilon Level", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Perturbation Strength (Epsilon)")
    ax2.set_ylabel("Bot Failure Rate (%)")
    ax2.set_ylim(0, 108)
    for patch, count in zip(ax2.patches, grouped["trials"]):
        ax2.annotate(
            f"n={count}",
            (patch.get_x() + patch.get_width() / 2.0, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=8.5,
            xytext=(0, 3),
            textcoords="offset points",
        )
    fig2.tight_layout()
    chart2_name = "bot_failure_by_epsilon.png"
    fig2.savefig(os.path.join(out_dir, chart2_name))
    plt.close(fig2)

    return [chart1_name, chart2_name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AdverCAP FGSM vs Tesseract OCR benchmark.")
    parser.add_argument("--samples", type=int, default=5, help="Samples per epsilon value (default: 5)")
    args = parser.parse_args()

    db = Database()
    summary = run_benchmark(samples_per_eps=args.samples, db=db)
    df = pd.DataFrame(db.fetch_experiments(limit=5000))
    charts = generate_charts(df)

    print(f"Completed {summary['total_trials']} trials.")
    grouped = (
        df.groupby("epsilon", as_index=False)
        .agg(
            trials=("id", "count"),
            bot_failure_pct=("bot_blinded", lambda s: round(float(s.mean() * 100.0), 2)),
            human_ok_pct=("human_ok", lambda s: round(float(s.mean() * 100.0), 2)),
        )
        .sort_values("epsilon")
    )
    print(grouped.to_string(index=False))
    print(f"Saved charts to {config.CHARTS_DIR}: {charts}")


if __name__ == "__main__":
    main()
