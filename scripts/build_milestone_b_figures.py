"""Build Milestone B publication figures (Figures 1-4) directly from verified JSON/JSONL outputs.

Uses convey-figure's Arc style (`arc_style_context`) and validated exporter
(`export_figure`: PDF + EPS + UTF-8 source-data TSV + 220-DPI PNG preview).
Every numerical value plotted is loaded directly from verified Suite B (3ea25a1,
4x1,000 reps) and Milestone A (PR #113, commit 41a4d8c) artifacts.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.stats import beta as beta_dist

DEFAULT_CONVEY_CANDIDATES = (
    Path.home() / ".agents/skills/convey-figure/scripts",
    Path.home() / ".claude/skills/convey-figure/scripts",
    Path.home() / "convey/skills/convey-figure/scripts",
)
arc = None
exp_fig = None
BLUE = BLUE_MID = TEAL = GREEN = ORANGE = AMBER = SLATE = SLATE_LT = INK = GREY_LINE = ""


def _load_convey_modules(convey_scripts: Path | None = None) -> None:
    """Resolve convey-figure scripts via CLI flag, env var, PYTHONPATH, or standard skill paths."""
    global arc, exp_fig, BLUE, BLUE_MID, TEAL, GREEN, ORANGE, AMBER, SLATE, SLATE_LT, INK, GREY_LINE
    if arc is not None and exp_fig is not None:
        return
    env_path = os.environ.get("CONVEY_FIGURE_SCRIPTS")
    candidates = []
    if convey_scripts is not None:
        cp = Path(convey_scripts)
        if not cp.is_dir():
            raise FileNotFoundError(f"--convey-scripts directory does not exist: {cp}")
        candidates.append(cp)
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(DEFAULT_CONVEY_CANDIDATES)
    for cand in reversed(candidates):
        if cand.is_dir():
            s = str(cand)
            if s in sys.path:
                sys.path.remove(s)
            sys.path.insert(0, s)
    import arc_style as _arc
    import export_figure as _exp_fig
    arc, exp_fig = _arc, _exp_fig
    BLUE = arc.ARC_PALETTE["focal_blue"][0]
    BLUE_MID = arc.ARC_PALETTE["focal_blue"][1]
    TEAL = arc.ARC_PALETTE["secondary_teal_green"][0]
    GREEN = arc.ARC_PALETTE["secondary_teal_green"][1]
    ORANGE = arc.ARC_PALETTE["warm_accent"][0]
    AMBER = arc.ARC_PALETTE["warm_accent"][1]
    SLATE = arc.ARC_PALETTE["muted_baselines"][0]
    SLATE_LT = arc.ARC_PALETTE["muted_baselines"][1]
    INK = arc.ARC_PALETTE["primary_ink"]
    GREY_LINE = arc.ARC_PALETTE["connector_grey"]

SUITE_B_DIR = Path("/mnt/weka/home/hgoodarzi/oxyformer-swarm/.swarm/final-cells/suite-b-2026-11-28/cert_3ea25a1_4x1000")
MA_DIR = Path("/mnt/weka/home/hgoodarzi/oxyformer-swarm/.swarm/final-cells/milestone-a-2026-12-01")
OUT_DIR = Path("/mnt/weka/home/hgoodarzi/oxyformer-swarm/.swarm/final-cells/milestone-b-2026-12-01/figures")

STATE_ABBR = {
    "01": "AL", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "12": "FL",
    "13": "GA", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA",
    "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT",
    "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN",
    "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI", "56": "WY",
}
COUNTY_NAMES = {
    "06037": "Los Angeles, CA",
    "06071": "San Bernardino, CA",
    "06029": "Kern, CA",
    "06065": "Riverside, CA",
    "06073": "San Diego, CA",
    "06059": "Orange, CA",
    "48201": "Harris, TX",
    "48113": "Dallas, TX",
    "39035": "Cuyahoga, OH",
    "39049": "Franklin, OH",
    "45045": "Greenville, SC",
    "29077": "Greene, MO",
    "04013": "Maricopa, AZ",
    "55079": "Milwaukee, WI",
    "36061": "New York, NY",
    "36047": "Kings, NY",
    "42003": "Allegheny, PA",
    "48485": "Wichita, TX",
    "27137": "St. Louis, MN",
}


def _title_panel(ax: plt.Axes, letter: str, title: str, x_letter: float = -0.02) -> None:
    """Place bold panel letter cleanly left of the title with zero overlap."""
    ax.annotate(letter, (0.0, 1.0), xycoords="axes fraction", xytext=(-18 if x_letter < 0 else 0, 8),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=11, fontweight="bold", annotation_clip=False)
    ax.set_title(title, loc="left", pad=9, fontweight="bold", fontsize=8.8)


def _row(panel: str, series: str, record: str, item: str, quantity: str, value, unit: str = "", note: str = "") -> dict:
    if value is None:
        val = "NA"
    elif isinstance(value, (float, np.floating)):
        val = f"{float(value):.12g}"
    else:
        val = value
    return dict(panel=panel, series=series, record=record, item=item, quantity=quantity,
                value=val, unit=unit, note=note)


def _save_and_export(fig: plt.Figure, stem: Path, rows: list[dict], panels: tuple[str, ...]) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    # Render crisp 220-DPI PNG preview directly from the same Matplotlib figure
    fig.savefig(stem.with_suffix(".png"), dpi=220, facecolor="white")
    exp_fig.export_figure(fig, stem, rows, panels, render_png=False)
    plt.close(fig)
    print(f"[OK] Exported {stem.name} (.pdf, .eps, .tsv, .png) — {len(rows)} TSV rows")


# ---------------------------------------------------------------------------
# Figure 1: Architecture schematic + Pre-registered Suite B (4x1,000) calibration
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    _load_convey_modules()
    scenarios = [
        ("SB1_null_spatial", "SB1: Null\n(150 km GP)"),
        ("SB2_nonlinear_interact", "SB2: Nonlinear\ninteraction"),
        ("SB3_sign_changing", "SB3: Sign-\nchanging"),
        ("SB4_flag3_heterosked_spatial", "SB4: Flag-3\nheterosked."),
    ]
    stats = {}
    for sc, _ in scenarios:
        files = sorted(glob.glob(str(SUITE_B_DIR / f"{sc}_shard_*_reps.jsonl")))
        recs = [json.loads(line) for f in files for line in open(f) if line.strip()]
        n_total = len(recs)
        assert n_total >= 1000, f"{sc}: expected >= 1000 reps, got {n_total}"
        stats[sc] = {}
        for m in ("A6+A7", "A6+GBM", "GBM+GBM"):
            ok_recs = [r for r in recs if r.get("status") == "ok" and r.get("models", {}).get(m, {}).get("status") == "ok"]
            n_ok = len(ok_recs)
            n_fail = n_total - n_ok
            fail_ub95 = float(beta_dist.ppf(0.95, n_fail + 1, n_ok)) if n_ok > 0 else 1.0
            est = np.array([r["models"][m]["est"] for r in ok_recs], dtype=float)
            psi_vec = np.array([r["models"][m]["psi_true"] for r in ok_recs], dtype=float)
            psi0 = float(np.mean(psi_vec)) if n_ok > 0 else 0.0
            sd = float(np.std(est - psi_vec, ddof=1)) if n_ok > 1 else 0.0
            bias_sd = abs(float(np.mean(est - psi_vec))) / sd if (n_ok > 1 and sd > 0) else None
            for se_key in ("state_cr1_t", "state", "sp100"):
                se = np.array([r["models"][m]["se"][se_key] for r in ok_recs], dtype=float)
                crit = (np.array([r["models"][m]["crit"]["state_cr1_t"] for r in ok_recs], dtype=float)
                        if se_key == "state_cr1_t" else np.full(n_ok, 1.95996398454))
                cov_n = int(np.sum(np.abs(est - psi_vec) <= crit * se)) if n_ok > 0 else 0
                cov_prop = cov_n / n_ok if n_ok > 0 else None
                lb95 = (float(beta_dist.ppf(0.05, cov_n, n_ok - cov_n + 1)) if cov_n > 0 else 0.0) if n_ok > 0 else None
                se_sd = float(np.mean(se)) / sd if (n_ok > 1 and sd > 0) else None
                stats[sc][(m, se_key)] = dict(
                    n=n_ok, n_total=n_total, n_fail=n_fail, fail_ub95=fail_ub95,
                    cov=cov_prop, lb95=lb95,
                    se_sd=se_sd, bias_sd=bias_sd, psi0=psi0,
                    is_null=bool(n_ok > 0 and np.all(np.abs(psi_vec) < 1e-12)),
                )

    rows: list[dict] = []
    with arc.arc_style_context():
        fig = plt.figure(figsize=(11.4, 4.7))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.15, 1.08], wspace=0.38,
                              left=0.03, right=0.98, top=0.87, bottom=0.22)

        # Panel A: Schematic
        ax_a = fig.add_subplot(gs[0, 0])
        ax_a.set_xlim(0, 10)
        ax_a.set_ylim(0, 10)
        ax_a.axis("off")
        ax_a.annotate("A", (0.0, 1.0), xycoords="axes fraction", xytext=(2, 8),
                      textcoords="offset points", ha="left", va="bottom",
                      fontsize=11, fontweight="bold", annotation_clip=False)
        ax_a.set_title("    OxyFormer v2 certified pipeline", loc="left", pad=9, fontweight="bold", fontsize=8.8)
        boxes = [
            (0.25, 7.85, 9.5, 1.65, arc.ARC_PASTELS["sky"], BLUE,
             "1. Physics & support geometry",
             "Transform-before-aggregate P_IO2 deficit (mmHg)\nWithin-stratum shift-or-stay d(A,X), 2 IQR caliper"),
            (0.25, 5.45, 9.5, 1.75, arc.ARC_PASTELS["sage"], TEAL,
             "2. Whole-cluster 5-fold cross-fitting",
             "A6-Q: frozen TabICLv2 regressor (<=30k rows)\nA7-g: TabICLv2 inner-ensemble Platt (matched)"),
            (0.25, 3.10, 9.5, 1.70, arc.ARC_PASTELS["peach"], ORANGE,
             "3. Doubly robust targeting & checks",
             "One-step EIF + scalar CV-TMLE (identity/logistic)\nSeparate shifted eval (bit-for-bit r_a invariance)"),
            (0.25, 0.60, 9.5, 1.85, arc.ARC_PASTELS["neutral_grey"], INK,
             "4. Calibrated inference & robustness",
             "State/stratum CR1 + t(df_eff-1), Conley 100 km\nLOO stratum/county + Cinelli-Hazlett RV & E-val"),
        ]
        for x, y, w, h, fc, ec, title, body in boxes:
            ax_a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.25",
                                          facecolor=fc, edgecolor=ec, linewidth=0.9))
            ax_a.text(x + 0.25, y + h - 0.34, title, fontsize=7.5, fontweight="bold", color=ec, va="top")
            ax_a.text(x + 0.25, y + h - 0.80, body, fontsize=6.4, color=INK, va="top", linespacing=1.28)
        for y_top, y_bot in ((7.85, 7.28), (5.45, 4.88), (3.10, 2.53)):
            ax_a.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top),
                          arrowprops=dict(arrowstyle="-|>", color=GREY_LINE, lw=1.0))
        rows.append(_row("A", "pipeline_schematic", "schematic", "oxyformer_v2_pipeline", "none", None, "", "no numerical values"))

        # Panel B: 95% Coverage across SB1-SB4
        ax_b = fig.add_subplot(gs[0, 1])
        _title_panel(ax_b, "B", "Suite B (4 x 1,000) 95% coverage")
        ax_b.axvspan(0.925, 1.0, color=arc.tint(TEAL, 0.90), zorder=0)
        ax_b.axvline(0.95, color=GREY_LINE, ls="--", lw=0.8, zorder=1)
        ax_b.axvline(0.925, color=ORANGE, ls=":", lw=1.0, zorder=1)
        ax_b.text(0.927, 3.48, "LB95 >= 0.925", fontsize=6.5, color=ORANGE, va="top", ha="left")
        ax_b.text(0.952, -0.48, "0.95", fontsize=6.5, color=SLATE, va="bottom", ha="left")

        # Compute pass/fail counts dynamically against all locked release gates
        def _pass_count(m_name: str, sk_name: str) -> int:
            n_ok_sc = 0
            for sc_key, _ in scenarios:
                s_val = stats[sc_key][(m_name, sk_name)]
                ok_cov = s_val["lb95"] is not None and s_val["lb95"] >= 0.925
                ok_se = s_val["se_sd"] is not None and 0.90 <= s_val["se_sd"] <= 1.10
                ok_bias = s_val["bias_sd"] is not None and s_val["bias_sd"] <= 0.20
                ok_fail = s_val["fail_ub95"] <= 0.01 and s_val["n_total"] >= 1000 and s_val["n"] > 1
                ok_null = True
                if s_val["is_null"] and s_val["cov"] is not None:
                    rej = int(round((1.0 - s_val["cov"]) * s_val["n"]))
                    ub95 = float(beta_dist.ppf(0.95, rej + 1, s_val["n"] - rej)) if rej < s_val["n"] else 1.0
                    ok_null = ub95 <= 0.075
                if ok_cov and ok_se and ok_bias and ok_fail and ok_null:
                    n_ok_sc += 1
            return n_ok_sc

        def _verdict_tag(m_name: str, sk_name: str) -> str:
            k = _pass_count(m_name, sk_name)
            return f"{k}/{len(scenarios)} {'PASS' if k == len(scenarios) else 'FAIL'}"

        series_b = [
            ("A6+A7", "state_cr1_t", f"A6+A7 certified (state CR1+t, {_verdict_tag('A6+A7', 'state_cr1_t')})", BLUE, "o", +0.20),
            ("A6+GBM", "state_cr1_t", f"A6+GBM (state CR1+t, {_verdict_tag('A6+GBM', 'state_cr1_t')})", TEAL, "s", +0.06),
            ("A6+A7", "state", f"A6+A7 unadjusted state z ({_verdict_tag('A6+A7', 'state')})", AMBER, "^", -0.08),
            ("A6+A7", "sp100", f"A6+A7 100 km Conley z ({_verdict_tag('A6+A7', 'sp100')})", ORANGE, "D", -0.22),
        ]
        y_base = np.arange(len(scenarios))[::-1]
        for m, sk, label, col, mk, off in series_b:
            labeled = False
            for idx, (sc, _) in enumerate(scenarios):
                s = stats[sc][(m, sk)]
                y = y_base[idx] + off
                if s["cov"] is not None and s["lb95"] is not None:
                    ax_b.plot([s["lb95"], s["cov"]], [y, y], color=col, lw=1.6, zorder=2)
                    ax_b.scatter([s["cov"]], [y], color=col, marker=mk, s=28, zorder=3,
                                 label=label if not labeled else None)
                    labeled = True
                    if m == "A6+A7" and sk == "state_cr1_t":
                        ax_b.text(s["cov"] + 0.004, y, f"{s['cov']*100:.1f}%", fontsize=6.8,
                                  color=BLUE, fontweight="bold", va="center", ha="left")
                    rows.append(_row("B", label, "summary", sc, "mean", float(s['cov']), "proportion", "empirical 95% coverage"))
                    rows.append(_row("B", label, "interval", sc, "ci_low", float(s['lb95']), "proportion", "one-sided 95% Clopper-Pearson LB95"))
                else:
                    rows.append(_row("B", label, "summary", sc, "mean", None, "proportion", "missing"))
                    rows.append(_row("B", label, "interval", sc, "ci_low", None, "proportion", "missing"))
                rows.append(_row("B", label, "summary", sc, "n", s["n"], "repetitions", f"n_total={s['n_total']}"))
            if not labeled:
                ax_b.scatter([], [], color=col, marker=mk, s=28, label=label)
        cov_los = [stats[sc][(m, sk)]["lb95"] for sc, _ in scenarios for m, sk, *_ in series_b
                   if stats[sc][(m, sk)]["lb95"] is not None]
        all_cov_lo = min(cov_los) if cov_los else 0.845
        ax_b.set_yticks(y_base)
        ax_b.set_yticklabels([lbl for _, lbl in scenarios])
        ax_b.set_xlim(min(0.845, all_cov_lo - 0.015), 1.018)
        ax_b.set_ylim(-0.55, 3.58)
        ax_b.set_xlabel("Empirical 95% coverage (whisker = LB95)")

        # Panel C: SE / Empirical SD and |Bias| / SD
        ax_c = fig.add_subplot(gs[0, 2])
        _title_panel(ax_c, "C", "Variance calibration (SE / SD)")
        ax_c.axvspan(0.90, 1.10, color=arc.tint(BLUE, 0.90), zorder=0)
        ax_c.axvline(1.00, color=GREY_LINE, ls="--", lw=0.8, zorder=1)
        ax_c.axvline(0.90, color=BLUE_MID, ls=":", lw=0.8, zorder=1)
        ax_c.axvline(1.10, color=BLUE_MID, ls=":", lw=0.8, zorder=1)
        ax_c.text(1.00, 3.48, "Gate [0.90, 1.10]", fontsize=6.5, color=BLUE, ha="center", va="top")

        series_c = [
            ("A6+A7", "state_cr1_t", f"A6+A7 state CR1+t ({_verdict_tag('A6+A7', 'state_cr1_t')})", BLUE, "o", +0.18),
            ("A6+GBM", "state_cr1_t", f"A6+GBM state CR1+t ({_verdict_tag('A6+GBM', 'state_cr1_t')})", TEAL, "s", +0.02),
            ("A6+A7", "sp100", f"A6+A7 100 km Conley ({_verdict_tag('A6+A7', 'sp100')})", ORANGE, "D", -0.16),
        ]
        for m, sk, label, col, mk, off in series_c:
            for idx, (sc, _) in enumerate(scenarios):
                s = stats[sc][(m, sk)]
                y = y_base[idx] + off
                if s["se_sd"] is not None and np.isfinite(s["se_sd"]):
                    ax_c.plot([1.0, s["se_sd"]], [y, y], color=arc.tint(col, 0.45), lw=1.2, zorder=2)
                    ax_c.scatter([s["se_sd"]], [y], color=col, marker=mk, s=28, zorder=3)
                    if m == "A6+A7" and sk == "state_cr1_t" and s["bias_sd"] is not None:
                        ax_c.text(s["se_sd"] + 0.014, y, f"{s['se_sd']:.3f} (|b|={s['bias_sd']:.2f})",
                                  fontsize=6.3, color=BLUE, va="center", ha="left")
                    rows.append(_row("C", label, "summary", sc, "mean", float(s['se_sd']), "ratio", f"|bias|/SD={s['bias_sd']:.12g}"))
                    rows.append(_row("C", f"{label} [|bias|/SD]", "summary", sc, "effect_size", float(s['bias_sd']), "ratio", "|bias|/empirical SD"))
                    rows.append(_row("C", f"{label} [|bias|/SD]", "summary", sc, "n", s["n"], "repetitions", f"n_total={s['n_total']}"))
                else:
                    rows.append(_row("C", label, "summary", sc, "mean", None, "ratio", "missing"))
                    rows.append(_row("C", f"{label} [|bias|/SD]", "summary", sc, "effect_size", None, "ratio", "missing"))
                    rows.append(_row("C", f"{label} [|bias|/SD]", "summary", sc, "n", s["n"], "repetitions", f"n_total={s['n_total']}"))
                rows.append(_row("C", label, "summary", sc, "n", s["n"], "repetitions", f"n_total={s['n_total']}"))
        all_se_vals = [stats[sc][(m, sk)]["se_sd"] for sc, _ in scenarios for m, sk, *_ in series_c
                       if stats[sc][(m, sk)]["se_sd"] is not None and np.isfinite(stats[sc][(m, sk)]["se_sd"])]
        se_lo = min(0.75, min(all_se_vals) - 0.04) if all_se_vals else 0.75
        se_hi = max(1.36, max(all_se_vals) + 0.24) if all_se_vals else 1.36
        ax_c.set_yticks(y_base)
        ax_c.set_yticklabels(["SB1", "SB2", "SB3", "SB4"])
        ax_c.set_xlim(se_lo, se_hi)
        ax_c.set_ylim(-0.55, 3.58)
        ax_c.set_xlabel("Mean estimated SE / empirical SD")

        handles, labels = ax_b.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7.0,
                   bbox_to_anchor=(0.66, 0.01), frameon=False, columnspacing=1.6, handletextpad=0.4)

        _save_and_export(fig, OUT_DIR / "fig1_suite_b_calibration", rows, ("A", "B", "C"))


# ---------------------------------------------------------------------------
# Figure 2: Multi-country biological & perinatal anchors (Peru, Colombia, Ecuador)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    _load_convey_modules()
    peru = json.load(open(MA_DIR / "peru_run_179519/peru_endes_milestone_a.json"))
    ecu_bw = json.load(open(MA_DIR / "ecuador_run_179523/ecuador_inec_peso_g_milestone_a.json"))
    ecu_lbw = json.load(open(MA_DIR / "ecuador_run_179523/ecuador_inec_lbw_milestone_a.json"))
    col_bw = json.load(open(MA_DIR / "colombia_run_179524/colombia_dane_bw_mid_g_milestone_a.json"))
    col_lbw = json.load(open(MA_DIR / "colombia_run_179524/colombia_dane_lbw_milestone_a.json"))
    col_vlbw = json.load(open(MA_DIR / "colombia_run_179524/colombia_dane_vlbw_milestone_a.json"))

    P_LBL = "A6-Q + A7-g (primary TabICLv2)"
    G_LBL = "A6-Q + B0_gbm_origin (g sensitivity)"
    N_LBL = "NULL cluster-permuted A within stratum"
    rows: list[dict] = []

    with arc.arc_style_context():
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(12.2, 4.35),
                                               gridspec_kw=dict(width_ratios=[1.05, 1.15, 1.05], wspace=0.62,
                                                                left=0.13, right=0.98, top=0.86, bottom=0.17))

        # Panel A: Peru ENDES child Hb
        _title_panel(ax_a, "A", f"Peru ENDES child Hb (n={peru['n_targets']:,})")
        ax_a.axvline(0.0, color=GREY_LINE, ls="--", lw=0.8)
        items_a = [
            ("A6+A7 (eq-cluster)", peru["results"]["equal_cluster"][P_LBL], BLUE, "o", True),
            ("A6+GBM (eq-cluster)", peru["results"]["equal_cluster"][G_LBL], TEAL, "s", False),
            ("A6+A7 (eq-child)", peru["results"]["equal_unit"][P_LBL], BLUE_MID, "^", True),
            ("A6+A7 (survey HV005)", peru["results"]["survey_hv005"][P_LBL], SLATE, "D", False),
            ("NULL permuted-A", peru["results"]["equal_cluster"][N_LBL], ORANGE, "x", False),
        ]
        y_a = np.arange(len(items_a))[::-1]
        for idx, (lbl, rec, col, mk, show_str) in enumerate(items_a):
            o = rec["one_step"]
            est, se_cl = o["per_mmhg"], o["se_cluster_per_mmhg"]
            ci_cl = (est - 1.96 * se_cl, est + 1.96 * se_cl)
            ci_st = o.get("ci95_stratum_cr1_t_per_mmhg")
            y = y_a[idx]
            if show_str and ci_st is not None:
                ax_a.plot(ci_st, [y, y], color=arc.tint(col, 0.55), lw=1.4, zorder=2)
                rows.append(_row("A", f"{lbl} [stratum CR1+t]", "interval", "peru_hb", "ci_low", float(ci_st[0]), "g/dL/mmHg", f"{peru['n_strata']}-dept CR1+t 95% CI"))
                rows.append(_row("A", f"{lbl} [stratum CR1+t]", "interval", "peru_hb", "ci_high", float(ci_st[1]), "g/dL/mmHg", f"{peru['n_strata']}-dept CR1+t 95% CI"))
            ax_a.plot(ci_cl, [y, y], color=col, lw=3.0, zorder=3)
            ax_a.scatter([est], [y], color=col, marker=mk, s=36, zorder=4)
            ax_a.text(max(ci_cl[1], ci_st[1] if (show_str and ci_st) else ci_cl[1]) + 0.0025, y,
                      f"{est:+.3f}", fontsize=6.6, color=col, fontweight="bold" if idx == 0 else "normal", va="center")
            rows.append(_row("A", lbl, "summary", "peru_hb", "effect_size", float(est), "g/dL/mmHg", f"G_eff={o['inference']['g_eff']:.12g}"))
            rows.append(_row("A", lbl, "interval", "peru_hb", "ci_low", float(ci_cl[0]), "g/dL/mmHg", "PSU cluster 95% CI"))
            rows.append(_row("A", lbl, "interval", "peru_hb", "ci_high", float(ci_cl[1]), "g/dL/mmHg", "PSU cluster 95% CI"))
            rows.append(_row("A", lbl, "summary", "peru_hb", "n", peru["n_targets"], "children", f"{peru['n_clusters']} PSUs, {peru['n_strata']} depts"))
        lo_a, hi_a = -0.022, 0.075
        for _, rec, _, _, show_str in items_a:
            o = rec["one_step"]
            lo_a = min(lo_a, o["per_mmhg"] - 1.96 * o["se_cluster_per_mmhg"] - 0.005)
            hi_a = max(hi_a, o["per_mmhg"] + 1.96 * o["se_cluster_per_mmhg"] + 0.018)
            ci_st = o.get("ci95_stratum_cr1_t_per_mmhg")
            if show_str and ci_st is not None:
                lo_a = min(lo_a, ci_st[0] - 0.005)
                hi_a = max(hi_a, ci_st[1] + 0.018)
        ax_a.set_yticks(y_a)
        ax_a.set_yticklabels([x[0] for x in items_a])
        ax_a.set_xlim(lo_a, hi_a)
        ax_a.set_xlabel(f"Raw Hb change (g/dL per mmHg)\nThick=PSU CI; thin={peru['n_strata']}-dept CR1+t")

        # Panel B: Cross-country birthweight replication (Colombia + Ecuador)
        _title_panel(ax_b, "B", "Fetal birthweight replication")
        ax_b.axvline(0.0, color=GREY_LINE, ls="--", lw=0.8)
        items_b = [
            ("Colombia A6+A7 (1-step)", col_bw["results"]["equal_cluster"][P_LBL], "1step", BLUE, "o", col_bw["n_targets"], True),
            ("Colombia A6+A7 (CV-TMLE)", col_bw["results"]["equal_cluster"][P_LBL], "tmle", BLUE_MID, "D", col_bw["n_targets"], False),
            ("Colombia A6+GBM", col_bw["results"]["equal_cluster"][G_LBL], "1step", TEAL, "s", col_bw["n_targets"], True),
            ("Colombia NULL", col_bw["results"]["equal_cluster"][N_LBL], "1step", ORANGE, "x", col_bw["n_targets"], False),
            ("Ecuador A6+A7 (1-step)", ecu_bw["results"]["equal_cluster"][P_LBL], "1step", BLUE, "o", ecu_bw["n_targets"], False),
            ("Ecuador A6+A7 (CV-TMLE)", ecu_bw["results"]["equal_cluster"][P_LBL], "tmle", BLUE_MID, "D", ecu_bw["n_targets"], False),
            ("Ecuador A6+GBM", ecu_bw["results"]["equal_cluster"][G_LBL], "1step", TEAL, "s", ecu_bw["n_targets"], False),
            ("Ecuador NULL", ecu_bw["results"]["equal_cluster"][N_LBL], "1step", ORANGE, "x", ecu_bw["n_targets"], False),
        ]
        y_b = np.arange(len(items_b))[::-1]
        ax_b.axhline(3.5, color=SLATE_LT, ls="-", lw=0.6)
        for idx, (lbl, rec, kind, col, mk, n_t, show_str) in enumerate(items_b):
            y = y_b[idx]
            if kind == "1step":
                o = rec["one_step"]
                est, se = o["per_mmhg"], o["se_cluster_per_mmhg"]
                ci_cl = (est - 1.96 * se, est + 1.96 * se)
                ci_st = o.get("ci95_stratum_cr1_t_per_mmhg")
            else:
                tm = rec["cv_tmle"]
                est, se = tm["cv_tmle_per_mmhg"], tm["se_cluster_per_mmhg"]
                ci_cl = (est - 1.96 * se, est + 1.96 * se)
                ci_st = None
            if show_str and ci_st is not None:
                ax_b.plot(ci_st, [y, y], color=arc.tint(col, 0.55), lw=1.4, zorder=2)
                rows.append(_row("B", f"{lbl} [stratum CR1+t]", "interval", "birthweight", "ci_low", float(ci_st[0]), "g/mmHg", "stratum CR1+t 95% CI"))
                rows.append(_row("B", f"{lbl} [stratum CR1+t]", "interval", "birthweight", "ci_high", float(ci_st[1]), "g/mmHg", "stratum CR1+t 95% CI"))
            ax_b.plot(ci_cl, [y, y], color=col, lw=2.8, zorder=3)
            ax_b.scatter([est], [y], color=col, marker=mk, s=32, zorder=4)
            ax_b.text(-7.85, y, f"{est:+.2f}", fontsize=6.4, color=col, ha="left", va="center",
                      fontweight="bold" if idx in (0, 4) else "normal")
            rows.append(_row("B", lbl, "summary", "birthweight", "effect_size", float(est), "g/mmHg", kind))
            rows.append(_row("B", lbl, "interval", "birthweight", "ci_low", float(ci_cl[0]), "g/mmHg", "cluster 95% CI"))
            rows.append(_row("B", lbl, "interval", "birthweight", "ci_high", float(ci_cl[1]), "g/mmHg", "cluster 95% CI"))
            rows.append(_row("B", lbl, "summary", "birthweight", "n", n_t, "births", "target births"))
        lo_b, hi_b = -8.1, 8.6
        for _, rec, kind, _, _, _, show_str in items_b:
            if kind == "1step":
                o = rec["one_step"]
                est_b, se_b = o["per_mmhg"], o["se_cluster_per_mmhg"]
                ci_st = o.get("ci95_stratum_cr1_t_per_mmhg")
                if show_str and ci_st is not None:
                    lo_b = min(lo_b, ci_st[0] - 2.3)
                    hi_b = max(hi_b, ci_st[1] + 0.6)
            else:
                tm = rec["cv_tmle"]
                est_b, se_b = tm["cv_tmle_per_mmhg"], tm["se_cluster_per_mmhg"]
            lo_b = min(lo_b, est_b - 1.96 * se_b - 2.3)
            hi_b = max(hi_b, est_b + 1.96 * se_b + 0.6)
        ax_b.set_yticks(y_b)
        ax_b.set_yticklabels([x[0] for x in items_b], fontsize=6.8)
        ax_b.set_xlim(lo_b, hi_b)
        ax_b.set_xlabel("Birthweight change (g per mmHg P_IO2 deficit)")

        # Panel C: Perinatal binary specificity (LBW vs VLBW)
        _title_panel(ax_c, "C", "Binary specificity (LBW vs VLBW)")
        ax_c.axvline(0.0, color=GREY_LINE, ls="--", lw=0.8)
        items_c = [
            ("Colombia LBW (<2.5 kg)\nA6+A7", col_lbw["results"]["equal_cluster"][P_LBL], BLUE, "o", col_lbw["n_targets"]),
            ("Colombia LBW\nA6+GBM", col_lbw["results"]["equal_cluster"][G_LBL], TEAL, "s", col_lbw["n_targets"]),
            ("Colombia LBW\nNULL", col_lbw["results"]["equal_cluster"][N_LBL], ORANGE, "x", col_lbw["n_targets"]),
            ("Ecuador LBW (<2.5 kg)\nA6+A7", ecu_lbw["results"]["equal_cluster"][P_LBL], BLUE_MID, "o", ecu_lbw["n_targets"]),
            ("Ecuador LBW\nNULL", ecu_lbw["results"]["equal_cluster"][N_LBL], ORANGE, "x", ecu_lbw["n_targets"]),
            ("Colombia VLBW (<1.5 kg)\nA6+A7", col_vlbw["results"]["equal_cluster"][P_LBL], SLATE, "D", col_vlbw["n_targets"]),
        ]
        y_c = np.arange(len(items_c))[::-1]
        for idx, (lbl, rec, col, mk, n_t) in enumerate(items_c):
            o = rec["one_step"]
            est, se = o["per_mmhg"] * 100.0, o["se_cluster_per_mmhg"] * 100.0
            ci_cl = (est - 1.96 * se, est + 1.96 * se)
            y = y_c[idx]
            ax_c.plot(ci_cl, [y, y], color=col, lw=2.8, zorder=3)
            ax_c.scatter([est], [y], color=col, marker=mk, s=34, zorder=4)
            ax_c.text(ci_cl[1] + 0.010, y, f"{est:+.3f} pp", fontsize=6.6, color=col, va="center",
                      fontweight="bold" if idx in (0, 5) else "normal")
            rows.append(_row("C", lbl.replace("\n", " "), "summary", "binary_birth", "effect_size", float(est), "pp/mmHg", f"G_eff={o['inference']['g_eff']:.12g}"))
            rows.append(_row("C", lbl.replace("\n", " "), "interval", "binary_birth", "ci_low", float(ci_cl[0]), "pp/mmHg", "cluster 95% CI"))
            rows.append(_row("C", lbl.replace("\n", " "), "interval", "binary_birth", "ci_high", float(ci_cl[1]), "pp/mmHg", "cluster 95% CI"))
            rows.append(_row("C", lbl.replace("\n", " "), "summary", "binary_birth", "n", n_t, "births", "target births"))
        lo_c, hi_c = -0.18, 0.25
        for _, rec, *_ in items_c:
            o = rec["one_step"]
            est_c, se_c = o["per_mmhg"] * 100.0, o["se_cluster_per_mmhg"] * 100.0
            lo_c = min(lo_c, est_c - 1.96 * se_c - 0.02)
            hi_c = max(hi_c, est_c + 1.96 * se_c + 0.10)
        ax_c.set_yticks(y_c)
        ax_c.set_yticklabels([x[0] for x in items_c], fontsize=6.8)
        ax_c.set_xlim(lo_c, hi_c)
        ax_c.set_xlabel("Risk change (percentage points per mmHg)")

        _save_and_export(fig, OUT_DIR / "fig2_biological_anchors", rows, ("A", "B", "C"))


# ---------------------------------------------------------------------------
# Figure 3: Exploratory US County Lung Cancer & Built-In Control Cancers
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    _load_convey_modules()
    ul = json.load(open(MA_DIR / "us_lung_run_179525/us_lung_milestone_a.json"))
    by_name = {r["spec"]["name"]: r for r in ul["runs"]}
    P_LBL = "A6-Q + A7-g (primary TabICLv2)"
    N_LBL = "NULL permuted-A within state (A6-Q + A7-g)"
    rows: list[dict] = []

    with arc.arc_style_context():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.75),
                                         gridspec_kw=dict(width_ratios=[1.30, 0.95], wspace=0.48,
                                                          left=0.22, right=0.97, top=0.88, bottom=0.14))

        # Panel A: Lung vs negative controls vs UV positive control
        _title_panel(ax_a, "A", "US county cancer specificity ladder (A6+A7)")
        ax_a.axvline(0.0, color=GREY_LINE, ls="--", lw=0.8)
        specs_a = [
            ("lung_within_state_d2_c2", "Lung: within-state d2 c2 (primary)", BLUE, "o"),
            ("lung_within_state_d5_c3", "Lung: within-state d5 c3", BLUE_MID, "o"),
            ("lung_national_no_fe_d5_c3", "Lung: national no-FE d5 c3", BLUE_MID, "^"),
            ("male_lung_within_state_d2_c2", "Male lung (within-state d2 c2)", TEAL, "s"),
            ("female_lung_within_state_d2_c2", "Female lung (within-state d2 c2)", TEAL, "s"),
            ("breast_negctrl_d2_c2", "Neg. control: breast cancer", SLATE, "D"),
            ("prostate_negctrl_d2_c2", "Neg. control: prostate cancer", SLATE, "D"),
            ("colorectal_negctrl_d2_c2", "Neg. control: colorectal cancer", SLATE, "D"),
            ("melanoma_posctrl_no_uv_d2_c2", "Pos. control: melanoma (no UV)", ORANGE, "v"),
            ("melanoma_posctrl_with_uv_d2_c2", "Pos. control: melanoma (+UV)", AMBER, "v"),
        ]
        lo_3a = min(-3.7, min(by_name[sp]["results"][P_LBL]["one_step"]["ci95_sp100_per_mmhg"][0] for sp, *_ in specs_a) - 0.15)
        hi_3a = max(3.85, max(by_name[sp]["results"][P_LBL]["one_step"]["ci95_sp100_per_mmhg"][1] for sp, *_ in specs_a) + 0.85)
        label_x_3a = hi_3a - 0.67
        clip_lo_3a, clip_hi_3a = lo_3a + 0.04, label_x_3a - 0.08
        y_a = np.arange(len(specs_a))[::-1]
        ax_a.axhline(4.5, color=SLATE_LT, lw=0.6)
        ax_a.axhline(1.5, color=SLATE_LT, lw=0.6)
        for idx, (sp, lbl, col, mk) in enumerate(specs_a):
            r = by_name[sp]
            o = r["results"][P_LBL]["one_step"]
            est = o["per_mmhg"]
            ci_100 = o["ci95_sp100_per_mmhg"]
            ci_st = o.get("ci95_state_cr1_t_per_mmhg")
            y = y_a[idx]
            if ci_st is not None:
                st_lo, st_hi = max(ci_st[0], clip_lo_3a), min(ci_st[1], clip_hi_3a)
                if st_lo <= st_hi:
                    ax_a.plot([st_lo, st_hi], [y, y], color=arc.tint(col, 0.55), lw=1.3, zorder=2)
                if ci_st[0] < clip_lo_3a:
                    ax_a.scatter([clip_lo_3a], [y], color=arc.tint(col, 0.35), marker="<", s=16, zorder=3)
                if ci_st[1] > clip_hi_3a:
                    ax_a.scatter([clip_hi_3a], [y], color=arc.tint(col, 0.35), marker=">", s=16, zorder=3)
                rows.append(_row("A", f"{lbl} [state CR1+t]", "interval", sp, "ci_low", float(ci_st[0]), "cases/100k/mmHg", "state CR1+t 95% CI"))
                rows.append(_row("A", f"{lbl} [state CR1+t]", "interval", sp, "ci_high", float(ci_st[1]), "cases/100k/mmHg", "state CR1+t 95% CI"))
            ax_a.plot(ci_100, [y, y], color=col, lw=3.0, zorder=3)
            ax_a.scatter([est], [y], color=col, marker=mk, s=34, zorder=4)
            ax_a.text(label_x_3a, y, f"{est:+.2f}", fontsize=6.6, color=col, va="center", ha="left",
                      fontweight="bold" if idx in (0, 8, 9) else "normal")
            rows.append(_row("A", lbl, "summary", sp, "effect_size", float(est), "cases/100k/mmHg", f"G_eff={o['inference']['g_eff']:.12g}"))
            rows.append(_row("A", lbl, "interval", sp, "ci_low", float(ci_100[0]), "cases/100k/mmHg", "100 km Conley 95% CI"))
            rows.append(_row("A", lbl, "interval", sp, "ci_high", float(ci_100[1]), "cases/100k/mmHg", "100 km Conley 95% CI"))
            rows.append(_row("A", lbl, "summary", sp, "n", r["n_targets"], "counties", f"n_states={r['results'][P_LBL]['loo_state']['n_groups']}"))
        ax_a.set_yticks(y_a)
        ax_a.set_yticklabels([x[1] for x in specs_a], fontsize=7.0)
        ax_a.set_xlim(lo_3a, hi_3a)
        ax_a.set_xlabel("Age-adjusted incidence change (per 100k per mmHg)\nThick = 100 km Conley 95% CI; thin = state CR1+t 95% CI")

        # Panel B: Lung covariate-block sensitivity & LOO state envelope
        _title_panel(ax_b, "B", "Lung sensitivity & LOO state range")
        ax_b.axvline(0.0, color=GREY_LINE, ls="--", lw=0.8)
        prim_est = by_name["lung_within_state_d2_c2"]["results"][P_LBL]["one_step"]["per_mmhg"]
        ax_b.axvline(prim_est, color=arc.tint(BLUE, 0.50), ls=":", lw=1.0)
        specs_b = [
            ("lung_within_state_d2_c2", "Primary (all 22 covs)", BLUE, "o"),
            ("lung_d2_plus_lifestyle", "+4 lifestyle covs", TEAL, "s"),
            ("lung_d2_drop_smoking", "Drop smoking block", SLATE, "D"),
            ("lung_d2_drop_demo_ses", "Drop demo/SES block", SLATE, "D"),
            ("lung_d2_drop_env", "Drop environment block", SLATE, "D"),
        ]
        y_b = np.arange(len(specs_b) + 1)[::-1]
        for idx, (sp, lbl, col, mk) in enumerate(specs_b):
            r = by_name[sp]
            p = r["results"][P_LBL]
            o = p["one_step"]
            loo = p["loo_state"]
            est = o["per_mmhg"]
            ci_100 = o["ci95_sp100_per_mmhg"]
            y = y_b[idx]
            ax_b.plot(ci_100, [y, y], color=col, lw=2.6, zorder=3)
            ax_b.plot([loo["min_loo_per_mmhg"], loo["max_loo_per_mmhg"]], [y - 0.17, y - 0.17],
                      color=arc.tint(INK, 0.35), lw=1.6, zorder=3)
            ax_b.scatter([est], [y], color=col, marker=mk, s=34, zorder=4)
            ax_b.text(0.06, y, f"{est:+.2f}", fontsize=6.6, color=col, va="center", ha="left")
            rows.append(_row("B", lbl, "summary", sp, "effect_size", float(est), "cases/100k/mmHg", "one-step EIF"))
            rows.append(_row("B", lbl, "interval", sp, "ci_low", float(ci_100[0]), "cases/100k/mmHg", "100 km Conley 95% CI"))
            rows.append(_row("B", lbl, "interval", sp, "ci_high", float(ci_100[1]), "cases/100k/mmHg", "100 km Conley 95% CI"))
            rows.append(_row("B", f"{lbl} [LOO range]", "interval", sp, "ci_low", float(loo['min_loo_per_mmhg']), "cases/100k/mmHg", f"min LOO ({loo['min_group']})"))
            rows.append(_row("B", f"{lbl} [LOO range]", "interval", sp, "ci_high", float(loo['max_loo_per_mmhg']), "cases/100k/mmHg", f"max LOO ({loo['max_group']})"))
            rows.append(_row("B", lbl, "summary", sp, "n", r["n_targets"], "counties", "target counties"))
        # Permuted-A null on d5_c3 (high-G_eff null check)
        r_null = by_name["lung_within_state_d5_c3"]["results"][N_LBL]["one_step"]
        y_null = y_b[-1]
        ax_b.plot(r_null["ci95_sp100_per_mmhg"], [y_null, y_null], color=ORANGE, lw=2.6, zorder=3)
        ax_b.scatter([r_null["per_mmhg"]], [y_null], color=ORANGE, marker="x", s=38, zorder=4)
        ax_b.text(r_null["ci95_sp100_per_mmhg"][1] + 0.05, y_null, f"{r_null['per_mmhg']:+.2f}",
                  fontsize=6.6, color=ORANGE, va="center", ha="left")
        rows.append(_row("B", "NULL permuted-A (d5 c3)", "summary", "lung_d5_c3_null", "effect_size",
                         float(r_null["per_mmhg"]), "cases/100k/mmHg", "within-state permuted-A null"))
        rows.append(_row("B", "NULL permuted-A (d5 c3)", "interval", "lung_d5_c3_null", "ci_low",
                         float(r_null["ci95_sp100_per_mmhg"][0]), "cases/100k/mmHg", "100 km Conley 95% CI"))
        rows.append(_row("B", "NULL permuted-A (d5 c3)", "interval", "lung_d5_c3_null", "ci_high",
                         float(r_null["ci95_sp100_per_mmhg"][1]), "cases/100k/mmHg", "100 km Conley 95% CI"))
        rows.append(_row("B", "NULL permuted-A (d5 c3)", "summary", "lung_d5_c3_null", "n",
                         by_name["lung_within_state_d5_c3"]["n_targets"], "counties", "target counties"))
        n_states_b = by_name["lung_within_state_d2_c2"]["results"][P_LBL]["loo_state"]["n_groups"]
        n_flips_b = sum(1 for sp, *_ in specs_b if by_name[sp]["results"][P_LBL]["loo_state"]["sign_flips_on_any_drop"])
        rows.append(_row("B", "loo_summary", "annotation", "lung_specs_sign_flips", "annotation", str(n_flips_b), "count", f"{n_states_b}-state LOO sign flips across plotted specs"))
        lo_3b = min(-2.35, prim_est - 0.15,
                    min(by_name[sp]["results"][P_LBL]["one_step"]["ci95_sp100_per_mmhg"][0] for sp, *_ in specs_b) - 0.15,
                    min(by_name[sp]["results"][P_LBL]["loo_state"]["min_loo_per_mmhg"] for sp, *_ in specs_b) - 0.15,
                    r_null["ci95_sp100_per_mmhg"][0] - 0.15)
        hi_3b = max(1.15, prim_est + 0.35,
                    max(by_name[sp]["results"][P_LBL]["one_step"]["ci95_sp100_per_mmhg"][1] for sp, *_ in specs_b) + 0.35,
                    max(by_name[sp]["results"][P_LBL]["loo_state"]["max_loo_per_mmhg"] for sp, *_ in specs_b) + 0.35,
                    r_null["ci95_sp100_per_mmhg"][1] + 0.35)
        ax_b.set_yticks(y_b)
        ax_b.set_yticklabels([x[1] for x in specs_b] + ["NULL permuted-A (d5 c3)"], fontsize=7.0)
        ax_b.set_xlim(lo_3b, hi_3b)
        ax_b.set_xlabel(f"Lung incidence change (per 100k per mmHg)\nOffset bar = {n_states_b}-state LOO range ({n_flips_b} sign flips)")

        _save_and_export(fig, OUT_DIR / "fig3_us_lung_controls", rows, ("A", "B"))


# ---------------------------------------------------------------------------
# Figure 4: Certified USALEEP Readout, Influence Concentration & LOO Diagnostics
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    _load_convey_modules()
    u_unit = json.load(open(MA_DIR / "usaleep_run_179517/usaleep_unit_scale/usaleep_within_state_d2_c2.json"))
    u_exact = json.load(open(MA_DIR / "usaleep_run_179517/usaleep_exact/usaleep_within_state_d2_c2.json"))
    P_LBL = "A6-Q + A7-g (primary TabICLv2)"
    G_LBL = "A6-Q + B0_gbm_origin (g sensitivity)"
    C_LBL = "B0_hist_gbm + B0_gbm_origin (classical)"
    N_LBL = "NULL permuted-A within state (A6-Q + A7-g)"
    rows: list[dict] = []

    with arc.arc_style_context():
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(12.2, 4.45),
                                               gridspec_kw=dict(width_ratios=[1.18, 1.0, 0.98], wspace=0.52,
                                                                left=0.16, right=0.98, top=0.86, bottom=0.16))

        # Panel A: Estimator & estimand ladder
        _title_panel(ax_a, "A", "USALEEP within-state d2 c2")
        ax_a.axvline(0.0, color=GREY_LINE, ls="--", lw=0.8)
        items_a = [
            ("unit_scale: A6+A7 (1-step)", u_unit["results"][P_LBL], "1step", BLUE, "o", u_unit["n_targets"]),
            ("unit_scale: A6+A7 (CV-TMLE)", u_unit["results"][P_LBL], "tmle", BLUE_MID, "D", u_unit["n_targets"]),
            ("unit_scale: A6+GBM", u_unit["results"][G_LBL], "1step", TEAL, "s", u_unit["n_targets"]),
            ("unit_scale: GBM+GBM", u_unit["results"][C_LBL], "1step", SLATE, "^", u_unit["n_targets"]),
            ("exact sens.: A6+A7 (1-step)", u_exact["results"][P_LBL], "1step", GREEN, "o", u_exact["n_targets"]),
            ("exact sens.: A6+A7 (CV-TMLE)", u_exact["results"][P_LBL], "tmle", GREEN, "D", u_exact["n_targets"]),
            ("NULL permuted-A (unit_scale)", u_unit["results"][N_LBL], "1step", ORANGE, "x", u_unit["n_targets"]),
        ]
        y_a = np.arange(len(items_a))[::-1]
        ax_a.axhline(2.5, color=SLATE_LT, lw=0.6)
        for idx, (lbl, rec, kind, col, mk, n_t) in enumerate(items_a):
            y = y_a[idx]
            if kind == "1step":
                o = rec["one_step"]
                est = o["per_mmhg"]
                ci_inner = o["ci95_sp100_per_mmhg"]
                ci_outer = o["ci95_state_cr1_t_per_mmhg"]
            else:
                tm = rec["cv_tmle"]
                est = tm["cv_tmle_per_mmhg"]
                ci_inner = tm["ci95_cluster_per_mmhg"]
                ci_outer = tm["state_cr1"]["ci95_state_cr1_t_per_mmhg"]
            ax_a.plot(ci_outer, [y, y], color=arc.tint(col, 0.55), lw=1.4, zorder=2)
            ax_a.plot(ci_inner, [y, y], color=col, lw=3.0, zorder=3)
            ax_a.scatter([est], [y], color=col, marker=mk, s=34, zorder=4)
            ax_a.text(ci_outer[1] + 0.004, y, f"{est:+.4f}", fontsize=6.4, color=col, va="center",
                      fontweight="bold" if idx in (0, 1) else "normal")
            rows.append(_row("A", lbl, "summary", "usaleep", "effect_size", float(est), "y/mmHg", kind))
            inner_note = "100 km Conley 95% CI" if kind == "1step" else "county cluster 95% CI"
            rows.append(_row("A", f"{lbl} [inner CI]", "interval", "usaleep", "ci_low", float(ci_inner[0]), "y/mmHg", inner_note))
            rows.append(_row("A", f"{lbl} [inner CI]", "interval", "usaleep", "ci_high", float(ci_inner[1]), "y/mmHg", inner_note))
            rows.append(_row("A", lbl, "interval", "usaleep", "ci_low", float(ci_outer[0]), "y/mmHg", "state_cr1_t 95% CI"))
            rows.append(_row("A", lbl, "interval", "usaleep", "ci_high", float(ci_outer[1]), "y/mmHg", "state_cr1_t 95% CI"))
            rows.append(_row("A", lbl, "summary", "usaleep", "n", n_t, "tracts", "target tracts"))
        lo_4a, hi_4a = -0.025, 0.142
        for _, rec, kind, *_ in items_a:
            ci_out = rec["one_step"]["ci95_state_cr1_t_per_mmhg"] if kind == "1step" else rec["cv_tmle"]["state_cr1"]["ci95_state_cr1_t_per_mmhg"]
            ci_in = rec["one_step"]["ci95_sp100_per_mmhg"] if kind == "1step" else rec["cv_tmle"]["ci95_cluster_per_mmhg"]
            lo_4a = min(lo_4a, ci_out[0] - 0.008, ci_in[0] - 0.008)
            hi_4a = max(hi_4a, ci_out[1] + 0.036, ci_in[1] + 0.036)
        ax_a.set_yticks(y_a)
        ax_a.set_yticklabels([x[0] for x in items_a], fontsize=6.8)
        ax_a.set_xlim(lo_4a, hi_4a)
        ax_a.set_xlabel("Life expectancy change (years / mmHg)\nThick = Conley/cluster CI; thin = state CR1+t CI")

        # Panel B: County influence concentration (computed dynamically from loaded USALEEP JSON)
        u_prim = u_unit["results"][P_LBL]
        g_eff_c = float(u_prim["one_step"]["inference"]["g_eff"])
        _title_panel(ax_b, "B", f"County variance share (G_eff={g_eff_c:.1f})")
        top_c = u_prim["loo_county"]["top_influential"][:8]
        top3_pct = sum(x["s_g"] for x in top_c[:3]) * 100.0
        y_b = np.arange(len(top_c))[::-1]
        for idx, item in enumerate(top_c):
            g = item["group"]
            lbl = COUNTY_NAMES.get(g, f"FIPS {g}")
            sg = item["s_g"] * 100.0
            col = ORANGE if idx < 3 else BLUE_MID
            y = y_b[idx]
            ax_b.plot([0, sg], [y, y], color=arc.tint(col, 0.40), lw=2.2, zorder=2)
            ax_b.scatter([sg], [y], color=col, s=36, zorder=3)
            ax_b.text(sg + 0.4, y, f"{sg:.1f}%", fontsize=6.6, color=col, va="center",
                      fontweight="bold" if idx < 3 else "normal")
            rows.append(_row("B", "county_share", "summary", lbl, "effect_size", float(sg), "percent",
                             f"FIPS={g}, loo={item['loo_per_mmhg']:.12g}"))
        rows.append(_row("B", "county_share", "summary", "all_counties", "n",
                         u_prim["one_step"]["inference"]["n_counties"], "counties", f"G_eff={g_eff_c:.12g}"))
        rows.append(_row("B", "county_share", "annotation", "top3_variance_share", "annotation", float(top3_pct), "percent", "sum of top 3 county variance shares"))
        max_sg_c = (top_c[0]["s_g"] * 100.0) if top_c else 0.0
        ax_b.set_yticks(y_b)
        ax_b.set_yticklabels([COUNTY_NAMES.get(x["group"], f"FIPS {x['group']}") for x in top_c], fontsize=6.8)
        ax_b.set_xlim(0, max(16.5, max_sg_c + 3.5))
        ax_b.set_xlabel("Share of county EIF variance s_g (%)")
        ax_b.text(0.97, 0.06, f"Top 3 counties\n= {top3_pct:.1f}% of variance\n(G_eff={g_eff_c:.1f} {'<' if g_eff_c < 30 else '>='} 30 gate)",
                  transform=ax_b.transAxes, fontsize=6.4, color=ORANGE, ha="right", va="bottom",
                  bbox=dict(boxstyle="round,pad=0.25", facecolor=arc.ARC_PASTELS["peach"], edgecolor=ORANGE, lw=0.6))

        # Panel C: Top-8 influential states LOO shift (all values derived from loaded JSON)
        loo_st = u_prim["loo_state"]
        n_states_u = int(loo_st["n_groups"])
        full_u = float(u_prim["one_step"]["per_mmhg"])
        rv_q1_u = float(u_prim["confounding_bounds"]["rv_q1"])
        flip_txt = "sign flip" if loo_st["sign_flips_on_any_drop"] else "0 sign flips"
        _title_panel(ax_c, "C", f"Leave-one-state-out ({n_states_u} states)")
        ax_c.axvline(0.0, color=GREY_LINE, ls="--", lw=0.8)
        ax_c.axvline(full_u, color=BLUE, ls=":", lw=1.1)
        top_s = loo_st["top_influential"][:8]
        y_c = np.arange(len(top_s))[::-1]
        xmax_c = max([0.0, full_u] + [x["loo_per_mmhg"] for x in top_s])
        xmin_c = min([-0.004, full_u - 0.006] + [x["loo_per_mmhg"] - 0.006 for x in top_s])
        for idx, item in enumerate(top_s):
            st = item["group"]
            abbr = STATE_ABBR.get(st, st)
            loo_v = item["loo_per_mmhg"]
            sg = item["s_g"] * 100.0
            y = y_c[idx]
            ax_c.plot([full_u, loo_v], [y, y], color=arc.tint(BLUE, 0.45), lw=2.0, zorder=2)
            ax_c.scatter([loo_v], [y], color=BLUE, s=34, zorder=3)
            ax_c.text(xmax_c + 0.005, y, f"{loo_v:+.4f} ({sg:.0f}%)", fontsize=6.3, color=INK, va="center", ha="left")
            rows.append(_row("C", "loo_state", "summary", f"drop_{abbr}", "effect_size", float(loo_v), "y/mmHg",
                             f"s_g={sg:.12g}%"))
            rows.append(_row("C", "loo_state_share", "summary", f"drop_{abbr}", "effect_size", float(sg), "percent",
                             "state EIF variance share"))
        rows.append(_row("C", "loo_state", "summary", "all_states", "n",
                         n_states_u, "states", f"full={full_u:.12g}, RV_q1={rv_q1_u:.12g}, {flip_txt}"))
        rows.append(_row("C", "loo_state_share", "summary", "all_states", "n",
                         n_states_u, "states", "total US states"))
        ax_c.set_yticks(y_c)
        ax_c.set_yticklabels([f"Drop {STATE_ABBR.get(x['group'], x['group'])}" for x in top_s], fontsize=6.8)
        ax_c.set_xlim(xmin_c, xmax_c + 0.027)
        ax_c.set_xlabel(f"LOO estimate (y/mmHg) & state share\nFull = {full_u:+.4f}; {flip_txt}; RV_q1={rv_q1_u:.3f}")

        _save_and_export(fig, OUT_DIR / "fig4_usaleep_diagnostics", rows, ("A", "B", "C"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build OxyFormer v2 Milestone B publication figures (PDF, EPS, TSV, PNG).")
    ap.add_argument("--suite-b-dir", type=Path, default=SUITE_B_DIR)
    ap.add_argument("--milestone-a-dir", type=Path, default=MA_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs/manuscript/figures")
    ap.add_argument("--convey-scripts", type=Path, default=None,
                    help="Path to convey-figure/scripts directory (also honors CONVEY_FIGURE_SCRIPTS and PYTHONPATH).")
    args = ap.parse_args()
    _load_convey_modules(args.convey_scripts)
    SUITE_B_DIR = args.suite_b_dir
    MA_DIR = args.milestone_a_dir
    OUT_DIR = args.out_dir
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("ALL 4 MILESTONE B FIGURES BUILT AND VALIDATED.")
