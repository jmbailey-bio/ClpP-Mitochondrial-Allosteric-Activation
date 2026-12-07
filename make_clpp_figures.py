#!/usr/bin/env python3
"""Generate 4 Publication-Grade 300-DPI Multi-Panel Figures for Human ClpP Allosteric Activation.

Strictly reads ONLY tracked empirical CSV and JSON outputs in the repository root.
Enforces compact 10.2-inch canvas width and >= 9.2 pt minimum Matplotlib font size
so every printed text element at 518.2 pt PDF embed width remains >= 6.5 pt.
Uses DejaVu Sans first for full Unicode glyph coverage (arrows, Angstroms, Greek,
subscripts/superscripts) with zero missing-glyph warnings.
Renders 2D analog chemical structures via RDKit MolDraw2DCairo at native 740x420 px
with addStereoAnnotation=False, darkened halogen atoms, and crisp Matplotlib tile headers.

Outputs:
  - figures/Figure1_ClpP_HPocket_Oligomeric_Gating_and_Triad_Geometry.png
  - figures/Figure2_ClpP_Conservation_C144R_Rescue_and_Perrault_ClinVar_3D.png
  - figures/Figure3_ClpP_Clinical_Pipeline_and_Dordaviprone_FAERS_Safety.png
  - figures/Figure4_ClpP_Benchmarks_CNS_MPO_and_RDKit_Analogs.png

Run via:
  uv run --python 3.12 --with numpy --with pandas --with matplotlib --with rdkit make_clpp_figures.py
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.3,
    "axes.titlesize": 10.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def make_figure1() -> None:
    df_s = pd.read_csv(ROOT / "clpp_sasa_summary.csv")
    df_c = pd.read_csv(ROOT / "clpp_pocket_contacts.csv")
    aud = json.loads((ROOT / "clpp_forensics_audit.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 8.1), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.145, right=0.935, top=0.925, bottom=0.095, wspace=0.33, hspace=0.38)

    # --- Panel A: Voronoi-Additive Inter-Subunit BSA Partitioning (all 12 ligand-bound assemblies) ---
    ax_a = fig.add_subplot(gs[0, 0])
    lig_df = df_s[df_s["ligand_ccd"] != "NONE"].copy()
    lig_df = lig_df.sort_values("bsa_total_a2", ascending=True).reset_index(drop=True)
    y = np.arange(len(lig_df))
    short_names = {
        "1TG6": "1TG6 FME",
        "9DW3": "9DW3 BO2",
        "8YLB": "8YLB Cmpd 1",
        "8HGK": "8HGK ZK53",
        "6DL7": "6DL7 ONC201",
        "9XYH": "9XYH OICR*",
        "7UVU": "7UVU TR-107",
        "9Z3C": "9Z3C DA29",
        "7UVR": "7UVR TR-65",
        "9PNC": "9PNC C144R",
        "9KUF": "9KUF 2068",
        "7WH5": "7WH5 ZG180",
    }
    labels_a = [short_names[r.pdb_id] for r in lig_df.itertuples()]
    ax_a.barh(y, lig_df["bsa_subunit_a_a2"], color="#1d4ed8", height=0.66, label="Subunit A")
    ax_a.barh(
        y,
        lig_df["bsa_subunit_b_a2"],
        left=lig_df["bsa_subunit_a_a2"],
        color="#ea580c",
        height=0.66,
        label="Subunit B",
    )
    for i, r in enumerate(lig_df.itertuples()):
        tag = f"{r.bsa_total_a2:.0f} ({r.pct_bsa_subunit_b:.1f}% B)" if r.bsa_subunit_b_a2 > 0 else f"{r.bsa_total_a2:.0f} (0% B)"
        col_txt = "#991b1b" if r.pdb_id == "9XYH" else "#1e293b"
        fw = "bold" if r.pdb_id in ("9XYH", "9DW3", "1TG6", "6DL7") else "normal"
        ax_a.text(r.bsa_total_a2 + 10, i, tag, va="center", ha="left", fontsize=9.2, color=col_txt, fontweight=fw)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels_a, fontsize=9.2)
    ax_a.set_xlim(0, 910)
    ax_a.set_ylim(-0.7, 13.5)
    ax_a.set_xlabel("Voronoi-Additive BSA (Å²)")
    ax_a.set_title("A. Inter-Subunit H-Pocket vs Active-Site BSA", loc="left", pad=6)
    ax_a.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=9.2, borderpad=0.24, columnspacing=1.0,
    )
    ax_a.grid(axis="x", linestyle="--", alpha=0.35)

    # --- Panel B: Two-Step Allosteric Gating (Ile75 Collar Diameter vs Handle 180-204 Ordering) ---
    ax_b = fig.add_subplot(gs[0, 1])
    cat_styles = {
        "ActiveSite_Occ": ("#059669", "P", "Active-site (1TG6/9DW3)"),
        "Heptamer_Inactive": ("#dc2626", "s", "Heptamer (apo/inh.)"),
        "C144R_Apo": ("#d97706", "D", "C144R apo (9PN7)"),
        "ClpX_Bound": ("#7c3aed", "^", "ClpX S153A (9DW0)"),
        "HPocket_Act": ("#2563eb", "o", "H-Pocket act. (n=9)"),
    }
    plotted_cats = set()
    for r in df_s.itertuples():
        if r.pdb_id in ("9DW1", "9XYJ", "9XYH"):
            ck = "Heptamer_Inactive"
        elif r.pdb_id == "9PN7":
            ck = "C144R_Apo"
        elif r.pdb_id == "9DW0":
            ck = "ClpX_Bound"
        elif r.pdb_id in ("1TG6", "9DW3"):
            ck = "ActiveSite_Occ"
        else:
            ck = "HPocket_Act"
        col, mk, lbl = cat_styles[ck]
        ax_b.scatter(
            r.axial_collar75_diam_a,
            r.handle_180_204_resolved,
            c=col,
            marker=mk,
            s=74,
            edgecolors="#0f172a",
            linewidths=0.7,
            zorder=4,
            label=lbl if ck not in plotted_cats else None,
        )
        plotted_cats.add(ck)

    # Carefully placed non-overlapping annotations (9PNC & 7UVU clearly separated from +1.69 A rescue!)
    ann_cfg = {
        "9DW1": ((31.52, 9.4), False),
        "9XYJ": ((31.22, 13.7), False),
        "9XYH": ((32.62, 9.4), True),
        "9PN7": ((31.65, 16.3), True),
        "9PNC": ((35.06, 17.4), True),
        "7UVU": ((33.82, 21.8), False),
        "6DL7": ((35.14, 21.9), False),
        "9DW0": ((35.04, 12.1), False),
        "1TG6": ((34.18, 25.0), True),
        "9DW3": ((32.15, 23.6), True),
    }
    for pid, ((tx, ty), bold) in ann_cfg.items():
        r = df_s[df_s["pdb_id"] == pid].iloc[0]
        txt = "9XYH\n(OICR)" if pid == "9XYH" else pid
        ax_b.annotate(
            txt,
            xy=(r["axial_collar75_diam_a"], r["handle_180_204_resolved"]),
            xytext=(tx, ty),
            fontsize=9.2,
            fontweight="bold" if bold else "normal",
            color="#991b1b" if pid == "9XYH" else "#0f172a",
            ha="left" if tx > r["axial_collar75_diam_a"] else "center",
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.8},
        )

    r_pn7 = df_s[df_s["pdb_id"] == "9PN7"].iloc[0]
    r_pnc = df_s[df_s["pdb_id"] == "9PNC"].iloc[0]
    ax_b.annotate(
        "",
        xy=(r_pnc["axial_collar75_diam_a"] - 0.06, r_pnc["handle_180_204_resolved"] - 0.12),
        xytext=(r_pn7["axial_collar75_diam_a"] + 0.08, r_pn7["handle_180_204_resolved"] + 0.12),
        arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 1.6, "ls": "--"},
        zorder=3,
    )
    ax_b.text(33.36, 17.15, "+1.69 Å\nrescue", fontsize=9.2, color="#b45309", ha="center", fontweight="bold")
    ax_b.set_xlim(30.72, 36.15)
    ax_b.set_ylim(8.1, 36.4)
    ax_b.set_xlabel("Axial Collar Diameter at Ile75 (Å)")
    ax_b.set_ylabel("Ordered Handle (180–204 / 25)")
    ax_b.set_title("B. Two-Step Axial Expansion & Handle Ordering", loc="left", pad=6)
    ax_b.legend(
        loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2, frameon=True,
        facecolor="white", framealpha=0.96, edgecolor="#cbd5e1", fontsize=9.2,
        handletextpad=0.18, borderpad=0.20, columnspacing=0.38, labelspacing=0.20,
    )
    ax_b.grid(True, linestyle="--", alpha=0.35)

    # --- Panel C: Catalytic Triad Geometry ---
    ax_c = fig.add_subplot(gs[1, 0])
    wt_tri = df_s[df_s["ser153_his178_a"].notna()].copy()
    rect = mpatches.Rectangle((1.9, 1.9), 1.6, 1.6, facecolor="#dcfce7", edgecolor="#16a34a", linestyle="--", lw=1.2, zorder=1)
    ax_c.add_patch(rect)
    # Placed clearly right of y-spine and above green box so it never touches the 4.0 tick or spine
    ax_c.text(2.05, 3.68, "Aligned triad\n(≤3.5 Å)", fontsize=9.2, color="#15803d", ha="left", va="bottom", fontweight="bold")

    for r in wt_tri.itertuples():
        if r.pdb_id in ("1TG6", "9DW3"):
            col, mk = "#059669", "P"
        elif r.pdb_id in ("9DW1", "9XYJ", "9XYH"):
            col, mk = "#dc2626", "s"
        elif r.pdb_id == "9PN7":
            col, mk = "#d97706", "D"
        else:
            col, mk = "#2563eb", "o"
        ax_c.scatter(r.ser153_his178_a, r.his178_asp227_a, c=col, marker=mk, s=74, edgecolors="#0f172a", lw=0.7, zorder=4)

    tri_ann = {
        "1TG6": ((3.75, 2.28), True),
        "9DW3": ((3.75, 3.02), True),
        "9PN7": ((5.55, 4.92), False),
        "6DL7": ((6.55, 5.44), False),
        "9DW1": ((8.55, 5.65), False),
        "9XYJ": ((9.48, 4.78), False),
        "9XYH": ((9.45, 3.82), True),
        "9KUF": ((8.35, 3.28), False),
    }
    for pid, ((tx, ty), bold) in tri_ann.items():
        r = wt_tri[wt_tri["pdb_id"] == pid].iloc[0]
        ax_c.annotate(
            pid,
            xy=(r["ser153_his178_a"], r["his178_asp227_a"]),
            xytext=(tx, ty),
            fontsize=9.2,
            fontweight="bold" if bold else "normal",
            color="#991b1b" if pid == "9XYH" else "#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.75},
        )
    ax_c.text(
        7.35, 2.38,
        "Active-site occupancy\n(Step 2) snaps His178\ninto catalytic alignment",
        fontsize=9.2, color="#334155", ha="center",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_c.set_xlim(1.55, 10.65)
    ax_c.set_ylim(1.75, 6.08)
    ax_c.set_xlabel("Ser153 Oγ – His178 Nε2 Distance (Å)")
    ax_c.set_ylabel("His178 Nδ1 – Asp227 Oδ (Å)")
    ax_c.set_title("C. Active-Site Occupancy Snaps Catalytic Triad", loc="left", pad=6)
    ax_c.grid(True, linestyle="--", alpha=0.35)

    # --- Panel D: Consensus H-Pocket Residue Contact BSA Heatmap ---
    ax_d = fig.add_subplot(gs[1, 1])
    cons_list = aud["consensus_hpocket_residues"]
    top12 = sorted(cons_list, key=lambda x: -x["mean_bsa_a2"])[:12]
    top12.sort(key=lambda x: (0 if x["dominant_subunit"] == "Subunit_A" else 1, x["resseq"]))
    res_ids = [x["resseq"] for x in top12]
    res_lbls = [f"{x['label']}{'A' if x['dominant_subunit']=='Subunit_A' else 'B'}" for x in top12]

    hp_pdbs = ["6DL7", "7UVR", "9PNC", "7UVU", "9Z3C", "9KUF", "8HGK", "7WH5", "8YLB", "9XYH"]
    mat = np.zeros((len(hp_pdbs), len(res_ids)), dtype=np.float64)
    for i, pid in enumerate(hp_pdbs):
        sub = df_c[df_c["pdb_id"] == pid]
        for j, rseq in enumerate(res_ids):
            vals = sub[sub["resseq"] == rseq]["bsa_a2"].values
            if len(vals) > 0:
                mat[i, j] = float(np.sum(vals))

    im = ax_d.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=65)
    ax_d.set_xticks(np.arange(len(res_ids)))
    ax_d.set_xticklabels(res_lbls, rotation=45, ha="right", fontsize=9.2)
    ax_d.set_yticks(np.arange(len(hp_pdbs)))
    ax_d.set_yticklabels([f"{p}*" if p == "9XYH" else p for p in hp_pdbs], fontsize=9.2)
    n_sub_a = sum(1 for x in top12 if x["dominant_subunit"] == "Subunit_A")
    ax_d.axvline(n_sub_a - 0.5, color="#dc2626", lw=1.4, ls="--")
    ax_d.axhline(len(hp_pdbs) - 1.5, color="#dc2626", lw=1.2, ls=":")
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.052, pad=0.03)
    cbar.set_label("BSA (Å²)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=9.2)
    ax_d.set_title("D. Consensus H-Pocket BSA (*9XYH Inhibitor)", loc="left", pad=6)

    fig.suptitle("Figure 1. Inter-Subunit H-Pocket SASA, Two-Step Allosteric Gating, and Triad Geometry of Human ClpP", fontsize=10.9, fontweight="bold", y=0.978)
    out_p = FIG_DIR / "Figure1_ClpP_HPocket_Oligomeric_Gating_and_Triad_Geometry.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p.name}")


def make_figure2() -> None:
    df_sasa = pd.read_csv(ROOT / "clpp_sasa_summary.csv")
    df_cv = pd.read_csv(ROOT / "clpp_clinvar_3d.csv")
    aud = json.loads((ROOT / "clpp_forensics_audit.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 8.0), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.085, right=0.975, top=0.925, bottom=0.085, wspace=0.28, hspace=0.39)

    # --- Panel A: Motif-Anchored 6-Species Ortholog Conservation ---
    # Reordered [H-pocket, Mature core, Catalytic triad] so blue % labels collide with ZERO neighboring bars!
    ax_a = fig.add_subplot(gs[0, 0])
    csum = aud["cross_species_conservation"]
    sp_order = ["Mouse", "E_coli", "S_aureus", "M_tuberculosis", "B_subtilis"]
    sp_lbls = ["Mouse\n(O88696)", "E. coli\n(P0A6G7)", "S. aureus\n(Q2G036)", "M. tuberc.\n(P9WPC5)", "B. subtilis\n(P80244)"]
    x = np.arange(len(sp_order))
    w = 0.25
    hp_v = [csum[s]["hpocket_identity_pct"] for s in sp_order]
    glob_v = [csum[s]["global_mature_57_250_identity_pct"] for s in sp_order]
    tri_v = [csum[s]["triad_identity_pct"] for s in sp_order]

    ax_a.bar(x - w, hp_v, width=w, color="#2563eb", label="H-pocket (18)")
    ax_a.bar(x, glob_v, width=w, color="#64748b", label="Core (194 aa)")
    ax_a.bar(x + w, tri_v, width=w, color="#059669", label="Triad (3)")
    for xi, hv, gv in zip(x, hp_v, glob_v):
        ax_a.text(xi - w, max(hv, gv) + 2.6, f"{hv:.0f}%", ha="center", va="bottom", fontsize=9.2, color="#1d4ed8", fontweight="bold")
    ax_a.text(
        2.45, 118,
        "Species switch: Human Trp146 → Bacterial Ile/Tyr\n(E. coli / S. aureus / B. subtilis: Ile; Mtb: Tyr)",
        ha="center", va="center", fontsize=9.2, color="#1e293b",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(sp_lbls, fontsize=9.2)
    ax_a.set_ylim(0, 152)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Identity vs Human Q16740 (%)")
    ax_a.set_title("A. Cross-Species Ortholog Conservation", loc="left", pad=6)
    ax_a.legend(
        loc="upper center", frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#cbd5e1", fontsize=9.2, ncol=3, borderpad=0.22,
        columnspacing=0.55, handletextpad=0.30, handlelength=1.1,
    )
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel B: Perrault C144R Chemical Rescue Forensics ---
    ax_b = fig.add_subplot(gs[0, 1])
    c144 = aud["c144r_rescue_audit"]
    metrics = ["Axial Collar\nIle75 (Å)", "Inter-Ring\nHeight (Å)", "Handle\n(res./25)", "TR-65 BSA\n(×10 Å²)"]
    v_pn7 = [c144["9PN7_C144R_apo"]["axial_collar75_diam_a"], c144["9PN7_C144R_apo"]["ring_height_a"], c144["9PN7_C144R_apo"]["handle_180_204_resolved"], 0.0]
    v_pnc = [c144["9PNC_C144R_TR65"]["axial_collar75_diam_a"], c144["9PNC_C144R_TR65"]["ring_height_a"], c144["9PNC_C144R_TR65"]["handle_180_204_resolved"], c144["9PNC_C144R_TR65"]["bsa_total_a2"] / 10.0]
    uvr_handle = float(df_sasa.loc[df_sasa["pdb_id"] == "7UVR", "handle_180_204_resolved"].iloc[0])
    v_uvr = [c144["7UVR_WT_TR65"]["axial_collar75_diam_a"], c144["7UVR_WT_TR65"]["ring_height_a"], uvr_handle, c144["7UVR_WT_TR65"]["bsa_total_a2"] / 10.0]
    xb = np.arange(len(metrics))
    wb = 0.25
    ax_b.bar(xb - wb, v_pn7, width=wb, color="#d97706", label="9PN7: C144R Apo")
    ax_b.bar(xb, v_pnc, width=wb, color="#2563eb", label="9PNC: C144R + TR-65")
    ax_b.bar(xb + wb, v_uvr, width=wb, color="#059669", label="7UVR: WT + TR-65")

    ax_b.text(0, 36.4, "+1.69 Å\n(WT exact)", ha="center", fontsize=9.2, color="#1d4ed8", fontweight="bold")
    ax_b.text(1, 42.4, "+0.98 Å", ha="center", fontsize=9.2, color="#1d4ed8", fontweight="bold")
    ax_b.text(2, 18.4, "+2.4 res.", ha="center", fontsize=9.2, color="#1d4ed8", fontweight="bold")
    ax_b.text(3, 59.5, "577 vs 570\n(R144: 4.4 Å)", ha="center", fontsize=9.2, color="#1e293b", fontweight="bold")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(metrics, fontsize=9.2)
    ax_b.set_ylim(0, 74)
    ax_b.set_ylabel("Structural / SASA Metric Value")
    ax_b.set_title("B. Perrault C144R Allosteric Rescue by TR-65", loc="left", pad=6)
    ax_b.legend(
        loc="upper left", frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#cbd5e1", fontsize=9.2, borderpad=0.24, labelspacing=0.20,
    )
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel C: ClinVar CLPP Missense Domain Map ---
    ax_c = fig.add_subplot(gs[1, 0])
    domains = [
        (1, 56, "#e2e8f0", "MTS\n1–56"),
        (57, 74, "#fed7aa", "Gate\n57–74"),
        (75, 179, "#dbeafe", "Globular Core"),
        (180, 204, "#bbf7d0", "Handle"),
        (205, 250, "#dbeafe", "Core"),
        (251, 277, "#e2e8f0", "C-tail"),
    ]
    for d0, d1, col, lbl in domains:
        ax_c.axvspan(d0, d1, color=col, alpha=0.58, zorder=0)

    # Clean non-overlapping domain labels in dedicated upper band (below top legend strip!)
    ax_c.text(28.5, 2.38, "MTS\n(1–56)", ha="center", va="center", fontsize=9.2, color="#334155", fontweight="bold")
    ax_c.annotate(
        "Gate\n(57–74)", xy=(65.5, 1.92), xytext=(65.5, 1.48), ha="center", va="center",
        fontsize=9.2, color="#9a3412", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#fff7ed", "edgecolor": "#fdba74", "alpha": 0.92},
    )
    ax_c.text(127.0, 2.44, "Globular Core", ha="center", va="center", fontsize=9.2, color="#1e3a8a", fontweight="bold")
    ax_c.text(192.0, 2.44, "Handle", ha="center", va="center", fontsize=9.2, color="#14532d", fontweight="bold")
    ax_c.text(227.5, 2.44, "Core", ha="center", va="center", fontsize=9.2, color="#1e3a8a", fontweight="bold")
    ax_c.text(264.0, 2.44, "Tail", ha="center", va="center", fontsize=9.2, color="#334155", fontweight="bold")

    plp_df = df_cv[df_cv["clin_class"] == "Pathogenic_LP"]
    vus_df = df_cv[df_cv["clin_class"] == "VUS"]
    conf_df = df_cv[df_cv["clin_class"] == "Conflicting"]

    rng = np.random.default_rng(2026)
    ax_c.scatter(vus_df["resseq"], 0.38 + rng.uniform(-0.15, 0.15, len(vus_df)), c="#64748b", alpha=0.68, s=30, label=f"VUS ({len(vus_df)}; 57% 3D)", zorder=3)
    ax_c.scatter(conf_df["resseq"], 1.02 + rng.uniform(-0.07, 0.07, len(conf_df)), c="#f59e0b", marker="^", s=48, edgecolors="#0f172a", lw=0.6, label=f"Conflict. ({len(conf_df)})", zorder=4)
    ax_c.scatter(plp_df["resseq"], 1.72 + rng.uniform(-0.09, 0.09, len(plp_df)), c="#dc2626", marker="D", s=62, edgecolors="#0f172a", lw=0.7, label=f"P/LP ({len(plp_df)}; 100%)", zorder=5)

    ax_c.annotate(
        "C144–W146–C147\n(T145P, C147S)", xy=(146, 1.78), xytext=(126, 2.13), ha="center", va="center",
        fontsize=9.2, color="#991b1b", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
    )
    ax_c.annotate(
        "Triad VUS:\nS153I, H178R", xy=(165, 0.44), xytext=(222, 1.02), ha="center", va="center",
        fontsize=9.2, color="#1d4ed8", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.0},
    )

    ax_c.set_xlim(1, 277)
    ax_c.set_ylim(0.0, 3.08)
    ax_c.set_yticks([0.38, 1.02, 1.72])
    ax_c.set_yticklabels(["VUS", "Conflict.", "P / LP"], fontsize=9.2)
    ax_c.set_xlabel("Human ClpP (Q16740) Residue Position")
    ax_c.set_title("C. ClinVar 3D-Domain Enrichment (p = 0.0208)", loc="left", pad=6)
    ax_c.legend(
        loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=9.2, handletextpad=0.18, borderpad=0.22, columnspacing=0.45,
    )

    # --- Panel D: 3D Distance to ONC201 H-Pocket (P/LP vs VUS) ---
    ax_d = fig.add_subplot(gs[1, 1])
    plp_3d_rows = plp_df[plp_df["resolved_in_3d"] == True].reset_index(drop=True)
    plp_3d = plp_3d_rows["dist_hpocket_onc_a"].astype(float).values
    vus_3d = vus_df[vus_df["resolved_in_3d"] == True]["dist_hpocket_onc_a"].astype(float).values

    bp = ax_d.boxplot(
        [plp_3d, vus_3d],
        positions=[0, 1],
        widths=0.40,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 1.8},
    )
    bp["boxes"][0].set_facecolor("#fecaca")
    bp["boxes"][1].set_facecolor("#e2e8f0")

    # Deterministic clean x-offsets so Tyr133His (8.28 A) sits on the left and leaders cross ZERO dots!
    plp_x_map = {
        "p.Ile100Thr": 0.02,
        "p.Tyr133His": -0.09,
        "p.Asp134His": 0.05,
        "p.Thr145Pro": 0.08,
        "p.Cys147Ser": 0.01,
        "p.Gly162Ser": -0.05,
        "p.Ile208Met": 0.04,
        "p.Glu221Lys": 0.00,
    }
    plp_x = np.array([plp_x_map.get(hp, 0.0) for hp in plp_3d_rows["hgvs_p"]], dtype=float)
    ax_d.scatter(plp_x, plp_3d, c="#dc2626", edgecolors="#0f172a", s=54, zorder=4)
    ax_d.scatter(np.ones(len(vus_3d)) + rng.uniform(-0.11, 0.11, len(vus_3d)), vus_3d, c="#64748b", alpha=0.72, s=32, zorder=3)

    ax_d.axhline(8.0, color="#2563eb", ls="--", lw=1.1, zorder=2)
    # Placed strictly below y=0 in dedicated clean bottom margin (zero overlap with dots or whiskers)
    ax_d.text(0.56, -2.7, "Dashed: 8.0 Å shell (OR = 4.57, exploratory)", fontsize=9.2, color="#1d4ed8", ha="center", va="bottom", fontweight="bold")

    # All 4 P/LP labels cleanly OFF y=8.0 dashed line with ZERO leader crossing Tyr133His!
    lbl_targets = {
        "p.Ile100Thr": (0.27, 2.0),
        "p.Asp134His": (0.27, 4.4),
        "p.Cys147Ser": (0.27, 6.7),
        "p.Thr145Pro": (0.27, 10.7),
    }
    for idx_r, row in plp_3d_rows.iterrows():
        hp = row["hgvs_p"]
        if hp in lbl_targets:
            tx, ty = lbl_targets[hp]
            ax_d.annotate(
                hp.replace("p.", ""),
                xy=(plp_x[idx_r], float(row["dist_hpocket_onc_a"])),
                xytext=(tx, ty),
                fontsize=9.2,
                color="#991b1b",
                fontweight="bold",
                va="center",
                arrowprops={"arrowstyle": "-", "color": "#dc2626", "lw": 0.85},
            )

    mwu_p = aud["clinvar_3d_audit"]["variant_level_stats"]["metrics"]["dist_hpocket_onc_a"]["mwu_plp_vs_vus_p"]
    mwu_q = aud["clinvar_3d_audit"]["variant_level_stats"]["metrics"]["dist_hpocket_onc_a"]["mwu_plp_vs_vus_bh_fdr_q"]
    n_blb_mis = aud["clinvar_3d_audit"]["n_benign_lb_missense_variants"]
    ax_d.text(
        0.52, 38.4,
        f"Median: {np.median(plp_3d):.2f} Å vs {np.median(vus_3d):.2f} Å\nExpl. MWU p = {mwu_p:.4f} (q = {mwu_q:.2f}; {n_blb_mis} Benign mis.)",
        ha="center", va="top", fontsize=9.2, color="#0f172a",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels([f"Pathogenic / LP\n(n = {len(plp_3d)})", f"3D-Resolved VUS\n(n = {len(vus_3d)})"], fontsize=9.2)
    ax_d.set_xlim(-0.42, 1.54)
    ax_d.set_ylim(-3.5, 39.5)
    ax_d.set_yticks([0, 5, 10, 15, 20, 25, 30, 35])
    ax_d.set_ylabel("Min 3D Dist. to ONC201 H-Pocket (Å)")
    ax_d.set_title("D. Exploratory 3D Proximity to H-Pocket", loc="left", pad=6)
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Figure 2. Cross-Species Conservation, Perrault C144R Rescue, and Live ClinVar 3D Mapping of CLPP", fontsize=10.9, fontweight="bold", y=0.978)
    out_p = FIG_DIR / "Figure2_ClpP_Conservation_C144R_Rescue_and_Perrault_ClinVar_3D.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p.name}")


def make_figure3() -> None:
    ct_sum = json.loads((ROOT / "clpp_clinical_trials_summary.json").read_text(encoding="utf-8"))
    df_ot = pd.read_csv(ROOT / "clpp_opentargets_constraint.csv")
    df_f = pd.read_csv(ROOT / "faers_clpp_context_results.csv")
    df_lbl = pd.read_csv(ROOT / "faers_clpp_label_audit.csv")
    faers_aud = json.loads((ROOT / "faers_clpp_audit.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 8.1), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.185, right=0.968, top=0.925, bottom=0.085, wspace=0.40, hspace=0.39)

    # --- Panel A: ClinicalTrials.gov v2 ClpP Pipeline ---
    ax_a = fig.add_subplot(gs[0, 0])
    ind_order = ["H3K27M_DMG_Glioma_CNS", "Solid_Neuroendocrine", "AML_Hematologic"]
    ind_labels = ["DMG / Glioma\n/ CNS", "Solid /\nNeuroend.", "AML /\nHeme"]
    imap = {x["indication_bucket"]: x for x in ct_sum["indication_summary"]}
    y = np.arange(len(ind_order))
    act = [imap[k]["active"] for k in ind_order]
    comp = [imap[k]["completed"] for k in ind_order]
    disc = [imap[k]["discontinued"] for k in ind_order]
    enr = [imap[k]["total_enrollment"] for k in ind_order]

    ax_a.barh(y, act, color="#059669", height=0.55, label="Active")
    ax_a.barh(y, comp, left=act, color="#3b82f6", height=0.55, label="Completed")
    ax_a.barh(y, disc, left=np.array(act) + np.array(comp), color="#dc2626", height=0.55, label="Discontinued")
    for i, k in enumerate(ind_order):
        tot = imap[k]["n_trials"]
        ax_a.text(tot + 0.35, i, f"{tot} (n={enr[i]:,})", va="center", ha="left", fontsize=9.2, fontweight="bold", color="#0f172a")

    ax_a.text(
        10.7, 2.88,
        "100% (31/31) basic-amine imipridones\n(27 ONC201, 4 ONC206: 3 CNS + 1 PCPG)",
        ha="center", va="center", fontsize=9.2, color="#1e293b",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(ind_labels, fontsize=9.2)
    ax_a.set_ylim(3.60, -0.95)
    ax_a.set_xlim(0, 21.5)
    ax_a.set_xlabel("Interventional Clinical Trials")
    ax_a.set_title("A. ClpP Clinical Pipeline (n = 31; 2,469 pts)", loc="left", pad=6)
    ax_a.legend(
        loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#cbd5e1", fontsize=9.2, borderpad=0.22, columnspacing=0.75, handletextpad=0.30,
    )
    ax_a.grid(axis="x", linestyle="--", alpha=0.35)

    # --- Panel B: Open Targets v4 10-Gene Constraint vs Safety Record Counts ---
    ax_b = fig.add_subplot(gs[0, 1])
    # gnomAD v4 LoF intolerance threshold (LOEUF < 0.60)
    ax_b.axvline(0.60, color="#dc2626", ls="--", lw=1.05, alpha=0.75)
    ax_b.text(0.585, -0.58, "gnomAD v4 LOEUF < 0.60", fontsize=9.2, color="#b91c1c", ha="right", va="bottom")

    for r in df_ot.itertuples():
        liab = int(r.n_safety_liabilities)
        if r.gene == "CLPP":
            col, sz = "#059669", 150
        elif r.gene in ("DRD2", "DRD3"):
            col, sz = "#dc2626", 115 + liab * 4.0
        elif float(r.lof_pLI) >= 0.9:
            col, sz = "#d97706", 92
        else:
            col, sz = "#3b82f6", 78
        ax_b.scatter(r.lof_oe_upper_loeuf, r.mis_z_score, s=sz, c=col, edgecolors="#0f172a", lw=0.8, alpha=0.88, zorder=4)

    ot_off = {
        "CLPP": (-0.06, 0.38),
        "CLPX": (0.025, 0.26),
        "LONP1": (0.03, 0.20),
        "HSPD1": (0.04, -0.05),
        "HSPE1": (-0.21, 0.14),
        "SDHA": (-0.04, 0.32),
        "SDHB": (0.035, -0.14),
        "TUFM": (-0.02, -0.46),
        "DRD2": (0.06, 0.14),
        "DRD3": (-0.03, -0.04),
    }
    for r in df_ot.itertuples():
        dx, dy = ot_off[r.gene]
        lbl = f"{r.gene} ({r.n_safety_liabilities})" if r.gene in ("DRD2", "DRD3") else (f"{r.gene} (0)" if r.gene == "CLPP" else r.gene)
        if r.gene == "DRD3":
            ax_b.annotate(
                lbl,
                xy=(r.lof_oe_upper_loeuf, r.mis_z_score),
                xytext=(0.575, 0.98),
                ha="right", va="center",
                fontsize=9.2, fontweight="bold", color="#991b1b",
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
            )
            continue
        ax_b.text(
            r.lof_oe_upper_loeuf + dx,
            r.mis_z_score + dy,
            lbl,
            fontsize=9.2,
            fontweight="bold" if r.gene in ("CLPP", "DRD2", "DRD3", "HSPD1") else "normal",
            color="#991b1b" if r.gene in ("DRD2", "DRD3") else ("#047857" if r.gene == "CLPP" else "#0f172a"),
        )

    ot_leg = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#059669", markeredgecolor="#0f172a", markersize=7.5, label="CLPP (0 rec.)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markeredgecolor="#0f172a", markersize=9.5, label="DRD2/3 (size ∝ rec.)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d97706", markeredgecolor="#0f172a", markersize=7.0, label="pLI ≥ 0.99 (0 rec.)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#3b82f6", markeredgecolor="#0f172a", markersize=6.5, label="Other axis"),
    ]
    ax_b.legend(
        handles=ot_leg, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2, frameon=True,
        facecolor="white", framealpha=0.95, edgecolor="#cbd5e1", fontsize=9.2,
        handletextpad=0.18, borderpad=0.22, columnspacing=0.45, labelspacing=0.20,
    )
    ax_b.set_xlim(0.08, 0.95)
    ax_b.set_ylim(-0.75, 5.75)
    ax_b.set_xlabel("gnomAD v4 LOEUF (lower = LoF intolerant)")
    ax_b.set_ylabel("gnomAD v4 Missense Z-Score")
    ax_b.set_title("B. Open Targets Constraint & Safety Records", loc="left", pad=6)
    ax_b.grid(True, linestyle="--", alpha=0.35)

    # --- Panel C: 8-Quarter Deduplicated FAERS Active-Comparator Forest Plot ---
    # Dedicated right-hand text column so x=0 dashed line crosses ZERO characters and whiskers NEVER overlap text!
    ax_c = fig.add_subplot(gs[1, 0])
    selected = [
        ("Glioma_CNS_Tumor_Only", "DORDAVIPRONE_vs_TEMOZOLOMIDE", "QTc_Arrhythmia_Syncope",            "Dord vs TMZ: QTc/Sync.*"),
        ("Glioma_CNS_Tumor_Only", "DORDAVIPRONE_vs_TEMOZOLOMIDE", "Neuropsychiatric_CNS_Fatigue",      "Dord vs TMZ: CNS"),
        ("Glioma_CNS_Tumor_Only", "DORDAVIPRONE_vs_TEMOZOLOMIDE", "Myelosuppression_Cytopenias",       "Dord vs TMZ: Myelo."),
        ("Glioma_CNS_Tumor_Only", "DORDAVIPRONE_vs_VORASIDENIB",  "Hepatotoxicity_Transaminitis",      "Dord vs Vor: Hepato.*"),
        ("All_Indications",       "DORDAVIPRONE_vs_VORASIDENIB",  "Neuropsychiatric_CNS_Fatigue",      "Dord vs Vor: CNS (All)"),
        ("All_Indications",       "DORDAVIPRONE_vs_TEMOZOLOMIDE", "Urinary_Tract_Infection_NegCtrl",   "Dord vs TMZ: UTI (All)*"),
        ("All_Indications",       "BORTEZOMIB_vs_TEMOZOLOMIDE",   "Peripheral_Neuropathy_Neurotoxicity", "Bort vs TMZ: Neuro."),
        ("All_Indications",       "BORTEZOMIB_vs_TEMOZOLOMIDE",   "QTc_Arrhythmia_Syncope",            "Bort vs TMZ: QTc (All)"),
    ]
    f_idx = {(r["stratum"], r["contrast"], r["ae_cluster"]): r for _, r in df_f.iterrows()}
    yf = np.arange(len(selected))
    ax_c.axvline(0.0, color="#475569", ls="--", lw=1.1, zorder=1)
    ax_c.axvline(8.7, color="#cbd5e1", ls="-", lw=0.9, zorder=1)

    for i, (st, ct, cl, lbl) in enumerate(selected):
        r = f_idx[(st, ct, cl)]
        ror = float(r["ror"])
        lo = float(r["ci95_low"])
        hi = float(r["ci95_high"])
        q = float(r["fdr_q_family"])
        l_ror = math.log2(ror)
        l_lo = max(-8.2, math.log2(lo))
        l_hi = min(8.2, math.log2(hi))
        col = "#dc2626" if (q < 0.05 and ror > 1.0) else ("#059669" if (q < 0.05 and ror < 1.0) else "#475569")
        ax_c.plot([l_lo, l_hi], [i, i], color=col, lw=2.0, zorder=3)
        if math.log2(lo) < -8.2:
            ax_c.scatter([-8.2], [i], color=col, marker="<", s=36, zorder=4)
        if math.log2(hi) > 8.2:
            ax_c.scatter([8.2], [i], color=col, marker=">", s=36, zorder=4)
        ax_c.scatter([l_ror], [i], color=col, s=54, edgecolors="#0f172a", lw=0.7, zorder=4)
        q_tag = "q<0.001" if q < 0.001 else (f"q={q:.3f}" if q < 0.05 else "NS")
        ror_str = f"{ror:.1f}" if ror >= 10 else (f"{ror:.2f}" if ror >= 0.1 else f"{ror:.3f}")
        ax_c.text(
            9.1, i, f"{ror_str} ({q_tag})",
            fontsize=9.2, color=col, va="center", ha="left",
            fontweight="bold" if q < 0.05 else "normal",
        )

    ax_c.text(
        4.4, 8.60,
        "Strict ECG-QT: 0/98 Dordaviprone\n(3 separated BH-FDR families)",
        fontsize=9.2, color="#334155", ha="center", va="center", style="italic",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#e2e8f0", "alpha": 0.96},
        zorder=6,
    )
    ax_c.set_yticks(yf)
    ax_c.set_yticklabels([x[3] for x in selected], fontsize=9.2)
    ax_c.set_ylim(9.35, -0.70)
    ax_c.set_xlim(-8.8, 17.8)
    ax_c.set_xticks([-8, -4, 0, 4, 8])
    ax_c.set_xlabel("log₂ ROR (95% CI; *Haldane +0.5; ▸ clipped ±8.2)")
    ax_c.set_title("C. FAERS Active-Comparator ROR (2.88M)", loc="left", pad=6)
    ax_c.grid(axis="x", linestyle="--", alpha=0.35)

    # --- Panel D: All-Indications FAERS Rate (%) vs FDA DailyMed SPL Section 5 Warnings ---
    ax_d = fig.add_subplot(gs[1, 1])
    drugs_ord = ["DORDAVIPRONE", "VORASIDENIB", "TEMOZOLOMIDE", "LOMUSTINE", "BORTEZOMIB"]
    drugs_lbl = ["Dordav.\n(n=119)", "Vorasid.\n(n=579)", "TMZ\n(n=1,789)", "Lomust.\n(n=86)", "Bortez.\n(n=4,536)"]
    cl_cols = [
        ("QTc_Arrhythmia_Syncope", "warn_qtc_arrhythmia", "QTc /\nSync."),
        ("Hypersensitivity_Cutaneous", "warn_hypersensitivity", "Hyper."),
        ("Hepatotoxicity_Transaminitis", "warn_hepatotoxicity", "Hepato."),
        ("Myelosuppression_Cytopenias", "warn_myelosuppression", "Myelo."),
        ("Peripheral_Neuropathy_Neurotoxicity", "warn_peripheral_neuropathy", "Neuro."),
        ("Urinary_Tract_Infection_NegCtrl", None, "UTI\n(Ctrl)"),
    ]
    lbl_map = {r["drug"]: r for _, r in df_lbl.iterrows()}
    dsum = faers_aud["drug_summary"]
    rate_mat = np.zeros((len(drugs_ord), len(cl_cols)), dtype=np.float64)
    warn_mat = np.zeros((len(drugs_ord), len(cl_cols)), dtype=int)
    card_sec53_mat = np.zeros((len(drugs_ord), len(cl_cols)), dtype=int)
    for i, d in enumerate(drugs_ord):
        ntot = max(1, dsum[d]["ps_all_indications"])
        for j, (cl_k, w_k, _) in enumerate(cl_cols):
            rate_mat[i, j] = 100.0 * dsum[d]["cluster_counts_all"][cl_k] / ntot
            if w_k is not None:
                warn_mat[i, j] = int(lbl_map[d][w_k])
            if d == "BORTEZOMIB" and cl_k == "QTc_Arrhythmia_Syncope" and int(lbl_map[d]["warn_cardiac_toxicity"]) == 1:
                card_sec53_mat[i, j] = 1

    ax_d.imshow(rate_mat, aspect="auto", cmap="OrRd", vmin=0, vmax=33)
    for i in range(len(drugs_ord)):
        for j in range(len(cl_cols)):
            val = rate_mat[i, j]
            wflag = warn_mat[i, j]
            c53 = card_sec53_mat[i, j]
            if wflag:
                txt = f"{val:.1f}%\n[SPL]"
            elif c53:
                txt = f"{val:.1f}%\n[5.3*]"
            else:
                txt = f"{val:.1f}%"
            tcol = "white" if val >= 16.0 else "#0f172a"
            ax_d.text(j, i, txt, ha="center", va="center", fontsize=9.2, color=tcol, fontweight="bold" if (wflag or c53) else "normal")
            if wflag:
                rect = mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#0f172a", lw=1.6)
                ax_d.add_patch(rect)
            elif c53:
                rect = mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#334155", lw=1.3, ls="--")
                ax_d.add_patch(rect)

    ax_d.set_xticks(np.arange(len(cl_cols)))
    ax_d.set_xticklabels([x[2] for x in cl_cols], fontsize=9.2)
    ax_d.set_yticks(np.arange(len(drugs_ord)))
    ax_d.set_yticklabels(drugs_lbl, fontsize=9.2)
    ax_d.set_xlabel("*5.3 = Velcade Sec. 5.3 Cardiac Toxicity (isolated QT note)", fontsize=9.2)
    ax_d.set_title("D. All-Ind. FAERS Rate (%) & DailyMed [SPL]", loc="left", pad=6)

    fig.suptitle("Figure 3. Clinical Pipeline, Open Targets Constraint, and Post-Approval FAERS Pharmacovigilance", fontsize=10.9, fontweight="bold", y=0.978)
    out_p = FIG_DIR / "Figure3_ClpP_Clinical_Pipeline_and_Dordaviprone_FAERS_Safety.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p.name}")


def render_mol_png_array(smiles: str, width: int = 740, height: int = 420) -> np.ndarray:
    """Render crisp native-resolution RDKit 2D chemical tiles (zero upscaling blur)."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = False
    opts.bondLineWidth = 3.0
    opts.minFontSize = 26
    opts.maxFontSize = 36
    opts.padding = 0.03
    opts.updateAtomPalette({9: (0.0, 0.48, 0.20), 17: (0.0, 0.48, 0.20), 35: (0.55, 0.15, 0.05)})
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    png_bytes = drawer.GetDrawingText()
    return plt.imread(io.BytesIO(png_bytes), format="png")


def make_figure4() -> None:
    df_b = pd.read_csv(ROOT / "clpp_benchmarks_rdkit.csv")
    df_a = pd.read_csv(ROOT / "clpp_analogs_rdkit.csv")

    fig = plt.figure(figsize=(10.2, 9.2), constrained_layout=False)
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.44], left=0.075, right=0.975, top=0.935, bottom=0.025, hspace=0.33)

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.28)
    bot_gs = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[1], wspace=0.08, hspace=0.26)

    # --- Panel A: cLogP vs Exact Wager Pfizer CNS MPO ---
    ax_a = fig.add_subplot(top_gs[0, 0])
    ax_a.axhspan(4.0, 6.2, color="#ecfdf5", alpha=0.55, zorder=0)
    ax_a.axhline(4.0, color="#059669", ls="--", lw=1.1)
    ax_a.text(1.62, 5.95, "CNS MPO ≥ 4.0 target zone (activators)", fontsize=9.2, color="#047857", fontweight="bold")

    # Exclude orthosteric BO2 and the oxidized 6DL7 CCD ONC artifact (plot true FDA dordaviprone ONC201_FDA instead!)
    hp_b = df_b[(df_b["mechanism"] != "Orthosteric_ActiveSite") & (df_b["ligand_ccd"] != "ONC")].copy()
    for r in hp_b.itertuples():
        col = "#dc2626" if r.basic_amine_herg_drd2_flag == 1 else "#d97706"
        mk = "s" if r.basic_amine_herg_drd2_flag == 1 else "D"
        ax_a.scatter(r.clogp, r.cns_mpo, c=col, marker=mk, s=66, edgecolors="#0f172a", lw=0.7, zorder=4)

    for r in df_a.itertuples():
        if r.analog_id == "CLPP-NON-4":
            col, mk, sz = "#0d9488", "^", 88
        elif r.series == "Imipridone_TR_Attenuated":
            col, mk, sz = "#2563eb", "o", 74
        else:
            col, mk, sz = "#059669", "o", 74
        ax_a.scatter(r.clogp, r.cns_mpo, c=col, marker=mk, s=sz, edgecolors="#0f172a", lw=0.85, zorder=5)
        p_lookup = "ONC201_FDA" if r.parent_ccd == "ONC" else r.parent_ccd
        par = hp_b[hp_b["ligand_ccd"] == p_lookup]
        if len(par) == 1:
            px, py = float(par.iloc[0]["clogp"]), float(par.iloc[0]["cns_mpo"])
            ax_a.annotate(
                "", xy=(r.clogp, r.cns_mpo), xytext=(px, py),
                arrowprops={"arrowstyle": "->", "color": "#94a3b8", "lw": 0.9, "ls": ":", "shrinkA": 5, "shrinkB": 5},
                zorder=2,
            )

    halo = {"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.86}

    # Clean non-crossing benchmark labels with dark #64748b leaders & white halos
    b_lbls = {
        "A1LZA":      ("8YLB",       (2.58, 5.66), "center"),
        "ONC201_FDA": ("ONC201",     (3.62, 5.66), "left"),
        "OY9":        ("TR-107",     (4.06, 5.34), "left"),
        "PJF":        ("TR-65",      (4.12, 5.02), "left"),
        "ZLL":        ("ZK53",       (4.30, 4.30), "left"),
        "A1EG3":      ("CLPP-2068",  (4.34, 3.82), "left"),
        "A1CRQ":      ("OICR-18704", (4.42, 3.44), "left"),
        "9DF":        ("ZG180",      (3.68, 2.52), "left"),
        "A1CZ5":      ("DA29",       (4.68, 2.52), "left"),
    }
    for ccd, (nm, (tx, ty), ha) in b_lbls.items():
        rr = hp_b[hp_b["ligand_ccd"] == ccd].iloc[0]
        ax_a.annotate(
            nm,
            xy=(rr["clogp"], rr["cns_mpo"]),
            xytext=(tx, ty),
            fontsize=9.2,
            ha=ha, va="center",
            color="#991b1b" if ccd != "9DF" else "#92400e",
            bbox=halo,
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.8},
            zorder=6,
        )

    # Clean non-crossing analog labels with dark #64748b leaders & white halos
    a_lbls = {
        "CLPP-NON-3": ("NON-3",           (1.66, 5.58), "left"),
        "CLPP-IMP-1": ("IMP-1",           (2.15, 5.34), "left"),
        "CLPP-NON-4": ("NON-4\n(inhib.)", (1.64, 4.82), "left"),
        "CLPP-IMP-2": ("IMP-2",           (1.94, 4.38), "left"),
        "CLPP-IMP-4": ("IMP-4",           (2.44, 4.10), "left"),
        "CLPP-IMP-3": ("IMP-3",           (3.78, 4.54), "left"),
        "CLPP-NON-2": ("NON-2",           (4.08, 4.78), "left"),
        "CLPP-NON-1": ("NON-1",           (3.15, 3.82), "center"),
    }
    for aid, (nm, (tx, ty), ha) in a_lbls.items():
        rr = df_a[df_a["analog_id"] == aid].iloc[0]
        col_t = "#0f766e" if aid == "CLPP-NON-4" else "#0f172a"
        ax_a.annotate(
            nm,
            xy=(rr["clogp"], rr["cns_mpo"]),
            xytext=(tx, ty),
            fontsize=9.2,
            ha=ha, va="center",
            color=col_t,
            fontweight="bold",
            bbox=halo,
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.8},
            zorder=7,
        )

    leg_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#dc2626", markeredgecolor="#0f172a", markersize=6.8, label="Bench. BasicFlag=1 (8/9)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#d97706", markeredgecolor="#0f172a", markersize=6.8, label="ZG180 (Neutral; MW 519)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563eb", markeredgecolor="#0f172a", markersize=6.8, label="IMP-1..4 (BasicFlag=0)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#059669", markeredgecolor="#0f172a", markersize=6.8, label="NON-1..3 act. (BasicFlag=0)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#0d9488", markeredgecolor="#0f172a", markersize=7.2, label="NON-4 hept. inhib. (Flag=0)"),
    ]
    ax_a.legend(
        handles=leg_handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#cbd5e1", fontsize=9.2, handletextpad=0.22, borderpad=0.22, labelspacing=0.18,
    )
    ax_a.set_xlim(1.56, 5.38)
    ax_a.set_ylim(2.28, 6.18)
    ax_a.set_xlabel("RDKit Crippen cLogP")
    ax_a.set_ylabel("Exact Wager Pfizer CNS MPO (0–6)")
    ax_a.set_title("A. CNS MPO & Basic-Amine Attenuation", loc="left", pad=6)
    ax_a.grid(True, linestyle="--", alpha=0.35)

    # --- Panel B: Symmetrical Constrained 6-DOF Dimer Relaxation ---
    ax_b = fig.add_subplot(top_gs[0, 1])
    x = np.arange(len(df_a))
    wb = 0.36
    an_vals = -df_a["typed_contact_proxy_au"].values
    par_vals = -df_a["parent_relaxed_proxy_au"].values
    ax_b.bar(x - wb / 2, par_vals, width=wb, color="#94a3b8", edgecolor="#475569", lw=0.4)
    bar_cols = [
        "#0d9488" if aid == "CLPP-NON-4" else ("#2563eb" if s == "Imipridone_TR_Attenuated" else "#059669")
        for aid, s in zip(df_a["analog_id"], df_a["series"])
    ]
    ax_b.bar(x + wb / 2, an_vals, width=wb, color=bar_cols, edgecolor="#0f172a", lw=0.4)

    for i, r in enumerate(df_a.itertuples()):
        an_h = -r.typed_contact_proxy_au
        par_h = -r.parent_relaxed_proxy_au
        # Place min Trp146 distance cleanly above the taller bar in each pair so it NEVER clips the gray parent bar!
        y_lbl = max(an_h, par_h) + 1.3
        ax_b.text(
            i + 0.04, y_lbl,
            f"{r.trp146_min_dist_a:.1f} Å",
            ha="center", va="bottom", fontsize=9.2, color="#0f172a", fontweight="bold",
        )

    b_leg = [
        mpatches.Patch(facecolor="#94a3b8", edgecolor="#475569", label="Symm. relaxed parent"),
        mpatches.Patch(facecolor="#2563eb", edgecolor="#0f172a", label="IMP-1..4 (0 <2.5 Å)"),
        mpatches.Patch(facecolor="#059669", edgecolor="#0f172a", label="NON-1..4 (0 <2.5 Å)"),
    ]
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([aid.replace("CLPP-", "") for aid in df_a["analog_id"]], rotation=25, ha="right", fontsize=9.2)
    ax_b.set_ylim(0, 76)
    ax_b.set_ylabel("|Typed Contact Proxy| (a.u.)")
    ax_b.set_title("B. Symm. Dimer Relaxation (Labels = min Trp146 Å)", loc="left", pad=6)
    ax_b.legend(
        handles=b_leg, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2, frameon=True,
        facecolor="white", framealpha=0.96, edgecolor="#cbd5e1", fontsize=9.2,
        borderpad=0.20, columnspacing=0.45, handletextpad=0.30, labelspacing=0.20,
    )
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)

    # --- Panel C: 2x4 Native High-Resolution RDKit 2D Analog Structure Grid ---
    fig.text(
        0.075, 0.515,
        "C. Stereochemically Explicit Hypotheses (8/8: PAINS = 0, Brenk = 0, BasicFlag = 0, <2.50 Å & Non-HB <2.80 Å = 0)",
        fontsize=9.6, fontweight="bold", color="#0f172a",
    )
    for idx, r in enumerate(df_a.itertuples()):
        row_i = idx // 4
        col_i = idx % 4
        ax_m = fig.add_subplot(bot_gs[row_i, col_i])
        img = render_mol_png_array(r.canonical_smiles, width=740, height=420)
        ax_m.imshow(img, interpolation="lanczos")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        border_col = "#0d9488" if r.analog_id == "CLPP-NON-4" else ("#2563eb" if r.series == "Imipridone_TR_Attenuated" else "#059669")
        for sp in ax_m.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.3)
        cip_disp = r.canonical_cip_stereo.replace(", ", ",")
        pnm = r.parent_name.replace("Dordaviprone (ONC201)", "ONC201")
        hdr = f"{r.analog_id} ({pnm})\n{cip_disp} | MPO {r.cns_mpo:.2f}"
        ax_m.set_title(hdr, fontsize=9.2, fontweight="bold", color="#0f172a", pad=3)

    fig.suptitle("Figure 4. Co-Crystallized Benchmark Audit and Stereochemically Explicit Non-Basic/Attenuated Analogs", fontsize=10.8, fontweight="bold", y=0.978)
    out_p = FIG_DIR / "Figure4_ClpP_Benchmarks_CNS_MPO_and_RDKit_Analogs.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p.name}")


def main() -> None:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()
    print("[DONE] Generated all 4 300-DPI figures cleanly from tracked CSV/JSON artifacts.")


if __name__ == "__main__":
    main()
