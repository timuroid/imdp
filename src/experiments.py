"""
Scenario runner for the AI-platform SimPy simulation.

Outputs:
  results/summary.csv
  results/requests_<scenario>.csv (optional)
  results/plots/*.png
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .simulation import SimConfig, ArrivalProfile, VerdictParams, run_simulation


def percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, q))


def summarize_replications(results: List[Dict[str, Any]], cfg: SimConfig, scenario_name: str):
    df_all = pd.concat([pd.DataFrame(r["records"]) for r in results], ignore_index=True)

    # Measurement window filter: count only requests that finish after warmup
    df_meas = df_all[df_all["t_end_s"].fillna(0) >= cfg.warmup_s].copy()

    # TTFT only for completed requests
    ttft = df_meas.loc[df_meas["status"] == "Completed", "ttft_s"].dropna().to_numpy(dtype=float)

    sla_share = float(np.mean(ttft <= cfg.ttft_sla_s)) if ttft.size else float("nan")

    # Stage waiting times (Completed)
    stage_cols = ["stage_wait_parser_s", "stage_wait_dlp_s", "stage_wait_moderation_s", "stage_wait_llm_s"]
    stage_means = {f"avg_{c}": float(df_meas.loc[df_meas["status"] == "Completed", c].mean()) for c in stage_cols}

    # Verdict shares (initial & final)
    v_init = df_meas["verdict_initial"].value_counts(normalize=True).to_dict()
    v_final = df_meas["verdict_final"].value_counts(normalize=True).to_dict()

    # Throughput (per replication averaged)
    meas_time = max(cfg.sim_time_s - cfg.warmup_s, 1e-9)
    completed_total = sum(r["completed_total"] for r in results)
    completed_success = sum(r["completed_success"] for r in results)
    completed_forbidden = sum(r["completed_forbidden"] for r in results)

    thr_total_rps = completed_total / (meas_time * len(results))
    thr_success_rps = completed_success / (meas_time * len(results))
    thr_total_rpm = thr_total_rps * 60.0
    thr_success_rpm = thr_success_rps * 60.0
    thr_total_rph = thr_total_rps * 3600.0
    thr_success_rph = thr_success_rps * 3600.0

    # Resource utilization + mean queue length
    util: Dict[str, float] = {}
    qlen: Dict[str, float] = {}
    for name in results[0]["monitors"].keys():
        util[name] = float(np.mean([r["monitors"][name].mean_utilization() for r in results]))
        qlen[name] = float(np.mean([r["monitors"][name].mean_queue() for r in results]))

    summary = {
        "scenario": scenario_name,
        "replications": len(results),

        # Key SLA/TTFT
        "ttft_avg_s": float(np.mean(ttft)) if ttft.size else float("nan"),
        "ttft_p95_s": percentile(ttft, 95),
        "ttft_p99_s": percentile(ttft, 99),
        "sla_share_ttft_le_60s": sla_share,

        # Throughput
        "throughput_total_rps": thr_total_rps,
        "throughput_success_rps": thr_success_rps,
        "throughput_total_rpm": thr_total_rpm,
        "throughput_success_rpm": thr_success_rpm,
        "throughput_total_rph": thr_total_rph,
        "throughput_success_rph": thr_success_rph,
        "completed_total": completed_total,
        "completed_success": completed_success,
        "completed_forbidden": completed_forbidden,

        # Utilization
        "util_parser": util["parser"],
        "util_dlp": util["dlp"],
        "util_moderation": util["moderation"],
        "util_llm": util["llm"],

        # Mean queue length
        "q_parser": qlen["parser"],
        "q_dlp": qlen["dlp"],
        "q_moderation": qlen["moderation"],
        "q_llm": qlen["llm"],

        # Verdicts (initial and final)
        "p_init_allowed": v_init.get("Allowed", 0.0),
        "p_init_quarantined": v_init.get("Quarantined", 0.0),
        "p_init_forbidden": v_init.get("Forbidden", 0.0),

        "p_final_allowed": v_final.get("Allowed", 0.0),
        "p_final_forbidden": v_final.get("Forbidden", 0.0),

        # Stage waiting (means)
        **stage_means,

        # Config subset
        "lambda_base_rps": cfg.arrival.base_lambda,
        "daily_peaks": cfg.arrival.enable_daily_peaks,
        "p_has_file": cfg.p_has_file,
        "parser_workers": cfg.parser_workers,
        "dlp_workers": cfg.dlp_workers,
        "moderation_workers": cfg.moderation_workers,
        "llm_requesters": cfg.llm_requesters,
        "p_allowed": cfg.verdicts.p_allowed,
        "p_quarantined": cfg.verdicts.p_quarantined,
        "p_forbidden": cfg.verdicts.p_forbidden,
        "p_quarantine_allow_after_mod": cfg.verdicts.p_quarantine_allow_after_moderation,
    }

    return summary, df_meas


def _ecdf(values: np.ndarray):
    if values.size == 0:
        return np.array([]), np.array([])
    x = np.sort(values)
    y = np.arange(1, x.size + 1) / x.size
    return x, y


def make_plots(plot_dir: str, df_requests: pd.DataFrame, df_summary: pd.DataFrame):
    os.makedirs(plot_dir, exist_ok=True)

    scenarios = df_summary["scenario"].tolist()

    # 1) TTFT boxplot by scenario
    plt.figure()
    data = []
    for sc in scenarios:
        vals = df_requests[(df_requests["scenario"] == sc) & (df_requests["status"] == "Completed")]["ttft_s"].dropna().to_numpy()
        data.append(vals)
    plt.boxplot(data, labels=scenarios, showfliers=False)
    plt.ylabel("TTFT, сек")
    plt.title("Распределение TTFT по сценариям (boxplot)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "ttft_boxplot.png"), dpi=160)
    plt.close()

    # 2) SLA share bar
    plt.figure()
    plt.bar(df_summary["scenario"], df_summary["sla_share_ttft_le_60s"])
    plt.ylim(0, 1.0)
    plt.ylabel("Доля")
    plt.title("Доля запросов с TTFT ≤ 60 сек (SLA)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "sla_share.png"), dpi=160)
    plt.close()

    # 3) Utilization (grouped bars)
    plt.figure()
    x = np.arange(len(df_summary))
    width = 0.2
    plt.bar(x - 1.5*width, df_summary["util_parser"], width, label="Parser")
    plt.bar(x - 0.5*width, df_summary["util_dlp"], width, label="DLP")
    plt.bar(x + 0.5*width, df_summary["util_moderation"], width, label="Moderation")
    plt.bar(x + 1.5*width, df_summary["util_llm"], width, label="LLM")
    plt.xticks(x, df_summary["scenario"], rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Utilization")
    plt.title("Загрузка ресурсов по сценариям")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "utilization.png"), dpi=160)
    plt.close()

    # 4) Average waiting time by stage (lines)
    plt.figure()
    cols = ["avg_stage_wait_parser_s", "avg_stage_wait_dlp_s", "avg_stage_wait_moderation_s", "avg_stage_wait_llm_s"]
    labels = ["Parser wait", "DLP wait", "Moderation wait", "LLM wait"]
    for c, lab in zip(cols, labels):
        plt.plot(df_summary["scenario"], df_summary[c], marker="o", label=lab)
    plt.ylabel("Секунды")
    plt.title("Среднее ожидание в очереди по этапам (Completed)")
    plt.xticks(rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "avg_waits.png"), dpi=160)
    plt.close()

    # -----------------------------
    # NEW PLOTS (for ≥7 figures)
    # -----------------------------

    # 5) DLP verdict shares (stacked bar) - initial verdict
    plt.figure()
    allowed = df_summary["p_init_allowed"].to_numpy()
    quar = df_summary["p_init_quarantined"].to_numpy()
    forb = df_summary["p_init_forbidden"].to_numpy()
    plt.bar(scenarios, allowed, label="Allowed")
    plt.bar(scenarios, quar, bottom=allowed, label="Quarantined")
    plt.bar(scenarios, forb, bottom=allowed + quar, label="Forbidden")
    plt.ylim(0, 1.0)
    plt.ylabel("Доля")
    plt.title("Доли DLP-вердиктов (initial) по сценариям")
    plt.xticks(rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "verdict_shares.png"), dpi=160)
    plt.close()

    # 6) TTFT ECDF/CDF by scenario
    plt.figure()
    for sc in scenarios:
        vals = df_requests[(df_requests["scenario"] == sc) & (df_requests["status"] == "Completed")]["ttft_s"].dropna().to_numpy()
        x_ecdf, y_ecdf = _ecdf(vals)
        if x_ecdf.size:
            plt.plot(x_ecdf, y_ecdf, label=sc)
    plt.xlabel("TTFT, сек")
    plt.ylabel("F(TTFT) — ECDF")
    plt.title("ECDF распределения TTFT по сценариям")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "ttft_ecdf.png"), dpi=160)
    plt.close()

    # 7) p95 and p99 TTFT by scenario
    plt.figure()
    plt.plot(df_summary["scenario"], df_summary["ttft_p95_s"], marker="o", label="p95")
    plt.plot(df_summary["scenario"], df_summary["ttft_p99_s"], marker="o", label="p99")
    plt.ylabel("Секунды")
    plt.title("p95 и p99 TTFT по сценариям")
    plt.xticks(rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "ttft_p95_p99.png"), dpi=160)
    plt.close()

    # Bonus: throughput (completed / minute)
    plt.figure()
    x = np.arange(len(df_summary))
    width = 0.35
    plt.bar(x - width/2, df_summary["throughput_total_rpm"], width, label="Total (rpm)")
    plt.bar(x + width/2, df_summary["throughput_success_rpm"], width, label="Success (rpm)")
    plt.xticks(x, df_summary["scenario"], rotation=25, ha="right")
    plt.ylabel("Запросов/мин")
    plt.title("Throughput по сценариям")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "throughput_rpm.png"), dpi=160)
    plt.close()


def scenarios() -> List[Tuple[str, SimConfig]]:
    base = SimConfig(
        sim_time_s=6*3600,
        warmup_s=1*3600,
        arrival=ArrivalProfile(base_lambda=0.08, enable_daily_peaks=False),
        p_has_file=0.20,
        parser_workers=2,
        dlp_workers=2,
        moderation_workers=1,
        llm_requesters=2,
    )

    sc: List[Tuple[str, SimConfig]] = []
    sc.append(("S1_base_small_caps", base))
    sc.append(("S2_more_dlp", replace(base, dlp_workers=4)))
    sc.append(("S3_more_llm_parallel", replace(base, llm_requesters=4)))
    sc.append(("S4_higher_load", replace(base, arrival=ArrivalProfile(base_lambda=0.12, enable_daily_peaks=False))))
    sc.append(("S5_more_files", replace(base, p_has_file=0.50)))
    sc.append(("S6_stricter_dlp", replace(base, verdicts=VerdictParams(
        p_allowed=0.70, p_quarantined=0.20, p_forbidden=0.10, p_quarantine_allow_after_moderation=0.50
    ))))
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results", help="Output directory (base)")
    ap.add_argument("--seed", type=int, default=42, help="Base seed")
    ap.add_argument("--replications", type=int, default=3, help="Replications per scenario")
    ap.add_argument("--save_requests", action="store_true", help="Save per-request CSV files")
    args = ap.parse_args()

    out_dir = args.out
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    req_rows: List[pd.DataFrame] = []

    for idx, (name, cfg) in enumerate(scenarios(), start=1):
        rep_results = []
        for r in range(args.replications):
            rep_seed = args.seed + idx*10_000 + r
            rep_results.append(run_simulation(cfg, seed=rep_seed))

        summary, df_meas = summarize_replications(rep_results, cfg, name)
        summary_rows.append(summary)

        df_meas = df_meas.copy()
        df_meas["scenario"] = name
        req_rows.append(df_meas)

        if args.save_requests:
            df_meas.to_csv(os.path.join(out_dir, f"requests_{name}.csv"), index=False)

    df_summary = pd.DataFrame(summary_rows).sort_values("scenario")
    df_requests = pd.concat(req_rows, ignore_index=True)

    df_summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    make_plots(plot_dir, df_requests, df_summary)

    print(f"Готово. Таблица: {os.path.join(out_dir, 'summary.csv')}")
    print(f"Графики: {plot_dir}")


if __name__ == "__main__":
    main()
