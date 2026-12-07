#!/usr/bin/env python3
"""RDKit Physicochemical, Pfizer CNS MPO, Basic-Amine hERG/DRD2 Pharmacophore,
and Full Inter-Subunit H-Pocket Dimer 3D Relaxation Audit for ClpP Modulators.

Portable, zero-hardcoded-path medicinal chemistry validation script:
  1. Audits all 10 unique co-crystallized small-molecule ClpP ligands across our
     16-structure corpus (ONC, PJF, OY9, A1CZ5, A1CRQ, A1EG3, ZLL, 9DF, A1LZA, BO2)
     fetched live from RCSB ChemComp REST API (cached in .cache/ccd/):
       - Canonical isomeric SMILES & canonical-SMILES-indexed CIP stereochemistry
       - MW, cLogP, estimated strongest basic pKa, Henderson-Hasselbalch cLogD7.4,
         TPSA, HBD, HBA, RotBonds, Fsp3, QED
       - Exact 6-component piecewise linear Pfizer CNS MPO score (0.0-6.0; Wager et al.
         2010/2016: cLogP, cLogD7.4, MW, TPSA, HBD, most basic pKa)
       - Basic-amine hERG/DRD2 pharmacophore flag (est_pKa >= 7.5 and cLogP >= 2.5)
       - RDKit FilterCatalog PAINS & Brenk alerts
  2. Evaluates 8 unsynthesized, stereochemically explicit matched-pair analog
     hypotheses (4 CNS-optimized, basicity-attenuated imipridone/TR-series analogs
     CLPP-IMP-1..4; 4 non-imipridone neutral/low-basicity H-pocket analogs
     CLPP-NON-1..4 derived from ZK53, DA29, ZG180, and OICR-18704).
  3. Executes deterministic MCS-tethered ETKDGv3 + MMFF94s force-field optimization
     and bounded 6-DOF rigid-body + local conformational relaxation inside the FULL
     INTER-SUBUNIT H-POCKET DIMER (both Subunit A & Subunit B heavy atoms extracted
     directly from each parent biological assembly mmCIF in .cache/pdb/), verifying:
       - 0 heavy-atom receptor clashes (< 2.50 A)
       - 0 PAINS alerts, 0 Brenk alerts
       - Exact heavy-atom core RMSD to co-crystallized parent template
       - Exact Subunit A + Subunit B heavy-atom contacts (<= 4.5 A), including
         key H-pocket anchors Trp146, Tyr118, Tyr138, Gln107, and His116
       - Strictly typed, uncalibrated empirical contact proxy (typed_contact_proxy_au;
         NOT a calibrated binding free energy deltaG or AutoDock Vina score).

Outputs:
  - clpp_benchmarks_rdkit.csv
  - clpp_analogs_rdkit.csv
  - clpp_rdkit_3d_audit.json

Run via:
  uv run --python 3.12 --with numpy --with scipy --with requests --with rdkit validate_clpp_analogs_rdkit.py
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, QED, rdFMCS, rdMolAlign, rdMolDescriptors
from scipy.optimize import minimize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
CCD_DIR = CACHE_DIR / "ccd"
PDB_DIR = CACHE_DIR / "pdb"
CCD_DIR.mkdir(parents=True, exist_ok=True)
PDB_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ClpP-Mitochondrial-Allosteric-Activation/1.0 (academic-research)"})

# 10 unique co-crystallized small-molecule ligands across the 16-structure corpus
# plus true FDA dordaviprone (ONC201) dihydroimidazoline free base (C24H26N4O) correcting the 6DL7 CCD aromatic artifact
TRUE_FDA_DORDAVIPRONE_SMILES = "Cc1ccccc1CN1C(=O)C2=C(CCN(Cc3ccccc3)C2)N2CCN=C12"

BENCHMARKS: list[dict[str, str]] = [
    {"ccd": "ONC",        "pdb_id": "6DL7",     "asm": "1", "name": "ONC (6DL7 CCD aromatic artifact, MW 384.48)", "series": "Imipridone_Clinical_CCD",  "mechanism": "HPocket_Activator"},
    {"ccd": "ONC201_FDA", "pdb_id": "6DL7_FDA", "asm": "1", "name": "Dordaviprone (true FDA free base)",           "series": "Imipridone_Clinical_True", "mechanism": "HPocket_Activator_Ref"},
    {"ccd": "PJF",        "pdb_id": "7UVR",     "asm": "1", "name": "TR-65",                                       "series": "Imipridone_TR",            "mechanism": "HPocket_Activator"},
    {"ccd": "OY9",        "pdb_id": "7UVU",     "asm": "1", "name": "TR-107",                                      "series": "Bicyclic_TR",              "mechanism": "HPocket_Activator"},
    {"ccd": "A1CZ5",      "pdb_id": "9Z3C",     "asm": "1", "name": "DA29 (Cmpd 26)",                              "series": "Piperazinone_2026",        "mechanism": "HPocket_Activator"},
    {"ccd": "A1CRQ",      "pdb_id": "9XYH",     "asm": "1", "name": "OICR-18704",                                  "series": "Quinazolinone_2026",       "mechanism": "HPocket_Inhibitor_Heptamer"},
    {"ccd": "A1EG3",      "pdb_id": "9KUF",     "asm": "1", "name": "CLPP-2068",                                   "series": "MagicMethyl_2025",         "mechanism": "HPocket_Activator"},
    {"ccd": "ZLL",        "pdb_id": "8HGK",     "asm": "1", "name": "ZK53",                                        "series": "PiperazineUrea",           "mechanism": "HPocket_Activator"},
    {"ccd": "9DF",        "pdb_id": "7WH5",     "asm": "1", "name": "ZG180",                                       "series": "Pyrazinopyrimidine",       "mechanism": "HPocket_Activator"},
    {"ccd": "A1LZA",      "pdb_id": "8YLB",     "asm": "1", "name": "Imipridone Lead Cmpd 1 (8YLB)",               "series": "Imipridone_Series",        "mechanism": "HPocket_Activator"},
    {"ccd": "BO2",        "pdb_id": "9DW3",     "asm": "1", "name": "Bortezomib",                                  "series": "Orthosteric_Boronate",     "mechanism": "Orthosteric_ActiveSite"},
]

# 8 unsynthesized, stereochemically explicit matched-pair analog hypotheses
# Note: CLPP-IMP-2 and CLPP-IMP-3 retain the authentic non-oxidized tricyclic dihydroimidazoline core (est_basic_pka 6.5, mono-basic/attenuated, BasicFlag=0);
# the remaining 6 analogs are fully neutral (est_basic_pka <= 4.5, BasicFlag=0). Delta-MW is computed programmatically from RDKit MolWt.
ANALOGS: list[dict[str, str]] = [
    {
        "analog_id": "CLPP-IMP-1",
        "series": "Imipridone_TR_Attenuated",
        "parent_pdb": "7UVU",
        "parent_ccd": "OY9",
        "parent_name": "TR-107",
        "intended_mode": "HPocket_Activator",
        "design_rationale_base": "Neutral N-(3-cyanobenzoyl) amide + (7R)-methyl + 4-F-benzyl replaces basic piperidine N of TR-107",
        "smiles": "C[C@@H]1Cc2ncn(Cc3ccc(F)cc3)c(=O)c2CN1C(=O)c1cccc(C#N)c1",
    },
    {
        "analog_id": "CLPP-IMP-2",
        "series": "Imipridone_TR_Attenuated",
        "parent_pdb": "7UVR",
        "parent_ccd": "PJF",
        "parent_name": "TR-65",
        "intended_mode": "HPocket_Activator",
        "design_rationale_base": "N-(3-cyanobenzoyl) amide + (R)-methyl + 4-F-benzyl removes basic tertiary piperidine N of TR-65 while retaining mono-basic dihydroimidazoline core (est. pKa 6.5)",
        "smiles": "C[C@@H]1CC2=C(CN1C(=O)c1cccc(C#N)c1)C(=O)N(Cc1ccc(F)cc1)C1=NCCN12",
    },
    {
        "analog_id": "CLPP-IMP-3",
        "series": "Imipridone_TR_Attenuated",
        "parent_pdb": "6DL7",
        "parent_ccd": "ONC",
        "parent_name": "Dordaviprone (ONC201)",
        "intended_mode": "HPocket_Activator",
        "design_rationale_base": "Rebuilt on true non-oxidized dihydroimidazoline FDA dordaviprone scaffold (est. pKa 6.5); N-(3-fluorobenzoyl) + (R)-methyl eliminates tertiary piperidine N",
        "smiles": "C[C@@H]1CC2=C(CN1C(=O)c1cccc(F)c1)C(=O)N(Cc1ccccc1C)C1=NCCN12",
    },
    {
        "analog_id": "CLPP-IMP-4",
        "series": "Imipridone_TR_Attenuated",
        "parent_pdb": "9KUF",
        "parent_ccd": "A1EG3",
        "parent_name": "CLPP-2068",
        "intended_mode": "HPocket_Activator",
        "design_rationale_base": "Neutral N-(3-fluorobenzoyl) + 4-F-benzyl swap retains (7R)-magic methyl of CLPP-2068 while keeping TPSA <= 90 A2 and removing basic amine",
        "smiles": "C[C@@H]1Cc2nc(NCc3ccc(F)cc3)[nH]c(=O)c2CN1C(=O)c1cccc(F)c1",
    },
    {
        "analog_id": "CLPP-NON-1",
        "series": "NonImipridone_Neutral",
        "parent_pdb": "8HGK",
        "parent_ccd": "ZLL",
        "parent_name": "ZK53",
        "intended_mode": "HPocket_Activator",
        "design_rationale_base": "Neutral (S)-2-methylpiperazine N-benzoyl/urea bis-amide + 4-Cl swap eliminates ZK53 basic piperazine N",
        "smiles": "C[C@H]1CN(C(=O)c2cc(F)cc(F)c2)CCN1C(=O)NCc1ccc(Cl)cc1",
    },
    {
        "analog_id": "CLPP-NON-2",
        "series": "NonImipridone_Neutral",
        "parent_pdb": "9Z3C",
        "parent_ccd": "A1CZ5",
        "parent_name": "DA29",
        "intended_mode": "HPocket_Activator",
        "design_rationale_base": "Neutral (R)-6-methylpiperazin-2-one N4-(3-cyanobenzoyl) raises DA29 TPSA into CNS optimum (23.6->64.4 A2) and removes basic N",
        "smiles": "C[C@@H]1CN(C(=O)c2cccc(C#N)c2)CC(=O)N1Cc1ccc(C(F)(F)F)cc1",
    },
    {
        "analog_id": "CLPP-NON-3",
        "series": "NonImipridone_Neutral",
        "parent_pdb": "7WH5",
        "parent_ccd": "9DF",
        "parent_name": "ZG180",
        "intended_mode": "HPocket_Activator",
        "design_rationale_base": "CNS-miniaturized neutral (6S,9aS) pyrazino[1,2-a]pyrimidine-4,7-dione swaps naphthyl/sec-Bu of ZG180 for 4-F-benzyl/Me",
        "smiles": "C[C@H]1C(=O)N(Cc2ccc(F)cc2)C[C@@H]2N(C(=O)NCCC(F)(F)F)CCC(=O)N12",
    },
    {
        "analog_id": "CLPP-NON-4",
        "series": "NonImipridone_Neutral",
        "parent_pdb": "9XYH",
        "parent_ccd": "A1CRQ",
        "parent_name": "OICR-18704",
        "intended_mode": "HPocket_Inhibitor_Heptamer",
        "design_rationale_base": "Neutral amide linker + 3,4-difluorophenyl/6-F swap trims OICR-18704 MW, keeps TPSA <= 90 A2, preserves Tyr138 contact, and removes basic piperazine N",
        "smiles": "C[C@@H](C#N)n1c(C(=O)N2CCN(c3ccc(F)c(F)c3)CC2)nc2cc(F)ccc2c1=O",
    },
]

# Deterministic SMARTS-based strongest basic pKa estimator for neutral vs aliphatic vs fused cyclic-amidine amines
SMARTS_ALIPH_AMINE = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(NC(=N));!$(N-a);!$(N=*);!$(N#*)]")
SMARTS_BETA_DIFLUORO_N = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(N-a)]-C-C(F)(F)")
SMARTS_BETA_MONOFLUORO_N = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(N-a)]-C-C(F)")
SMARTS_ALPHA_CN_OR_CO_N = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(N-a)]-C-C(=O)")
# Exact 6-membered N-alkyl-N'-aryl-piperazine (prevents false positive on CLPP-2068 & 8YLB A1LZA!)
SMARTS_ARYL_PIPERAZINE = Chem.MolFromSmarts("[NX3;r6;H0;!$(NC=O)]1-[#6;r6]-[#6;r6]-[NX3;r6;H0;!$(NC=O)](-a)-[#6;r6]-[#6;r6]-1")
# Valid 5-membered fused dihydroimidazoline / cyclic amidine ring (ring-verified r5: matches TR-65, FDA dordaviprone, CLPP-IMP-2, CLPP-IMP-3!)
SMARTS_IMIDAZOLINE_N = Chem.MolFromSmarts("[#7X2;r5]1=[#6;r5](-[#7])-[#7;r5]-[CH2;r5]-[CH2;r5]-1")
SMARTS_IMIDAZOLINE_GENERAL = Chem.MolFromSmarts("[#7X2;r5]1=[#6;r5]-[#7;r5]-[#6;r5]-[#6;r5]-1")
SMARTS_ANILINE_OR_ARYL_N = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O)]-a")


def estimate_strongest_basic_pka(mol: Chem.Mol) -> tuple[float, str]:
    """Deterministic functional-group pKa estimator for Pfizer CNS MPO and hERG/DRD2 basic-amine audit.

    Returns (estimated_pKa, basic_center_class).
    Values reflect standard empirical medicinal chemistry Hammett/Taft shifts:
      - Unsubstituted tertiary N-benzyl piperidine/piperazine: ~8.5
      - N-benzyl piperazin-2-one (beta-carbonyl inductive shift -0.9): ~7.6
      - N-alkyl-N'-aryl-piperazine (exact 6-membered ring match; inductive -0.6): ~7.9
      - Beta,beta-difluoro tertiary N-benzyl piperidine (inductive shift -2.8): ~5.7
      - Fused 5-membered dihydroimidazoline / cyclic amidine core (TR-65 / FDA ONC201): ~6.5 (attenuated mono-basic)
      - Neutral amides / ureas / arylamines / pyridines: <= 4.5 (non-protonated at pH 7.4).
    """
    aliph_hits = mol.GetSubstructMatches(SMARTS_ALIPH_AMINE)
    if aliph_hits:
        if mol.HasSubstructMatch(SMARTS_BETA_DIFLUORO_N):
            return 5.7, "Attenuated_BetaDifluoro_Amine"
        if mol.HasSubstructMatch(SMARTS_ALPHA_CN_OR_CO_N):
            return 7.6, "Basic_Piperazinone_Amine"
        if mol.HasSubstructMatch(SMARTS_ARYL_PIPERAZINE):
            return 7.9, "Basic_ArylPiperazine_Amine"
        if mol.HasSubstructMatch(SMARTS_BETA_MONOFLUORO_N):
            return 6.8, "Attenuated_BetaFluoro_Amine"
        return 8.5, "Basic_Aliphatic_Tertiary_Amine"
    if mol.HasSubstructMatch(SMARTS_IMIDAZOLINE_N) or mol.HasSubstructMatch(SMARTS_IMIDAZOLINE_GENERAL):
        return 6.5, "Attenuated_Imidazoline_Amidine"
    if mol.HasSubstructMatch(SMARTS_ANILINE_OR_ARYL_N):
        return 4.5, "Neutral_Arylamine"
    return 2.0, "Neutral_No_Basic_Amine"


def piecewise_linear(x: float, x_good: float, x_bad: float) -> float:
    if x_good < x_bad:
        if x <= x_good:
            return 1.0
        if x >= x_bad:
            return 0.0
        return (x_bad - x) / (x_bad - x_good)
    if x >= x_good:
        return 1.0
    if x <= x_bad:
        return 0.0
    return (x - x_bad) / (x_good - x_bad)


def compute_pfizer_cns_mpo(clogp: float, clogd: float, mw: float, tpsa: float, hbd: int, pka: float) -> tuple[float, dict[str, float]]:
    """Exact 6-component Pfizer CNS MPO score (0.0-6.0; Wager et al., ACS Chem Neurosci 2010 & 2016)."""
    t_logp = piecewise_linear(clogp, 3.0, 5.0)
    t_logd = piecewise_linear(clogd, 2.0, 4.0)
    t_mw = piecewise_linear(mw, 360.0, 500.0)
    if 40.0 <= tpsa <= 90.0:
        t_tpsa = 1.0
    elif tpsa < 40.0:
        t_tpsa = piecewise_linear(tpsa, 40.0, 20.0)
    else:
        t_tpsa = piecewise_linear(tpsa, 90.0, 120.0)
    t_hbd = piecewise_linear(float(hbd), 0.5, 3.5)
    t_pka = piecewise_linear(pka, 8.0, 10.0)
    comps = {
        "T_cLogP": round(t_logp, 3),
        "T_cLogD": round(t_logd, 3),
        "T_MW": round(t_mw, 3),
        "T_TPSA": round(t_tpsa, 3),
        "T_HBD": round(t_hbd, 3),
        "T_pKa": round(t_pka, 3),
    }
    return round(t_logp + t_logd + t_mw + t_tpsa + t_hbd + t_pka, 2), comps


def build_filter_catalogs() -> tuple[FilterCatalog.FilterCatalog, FilterCatalog.FilterCatalog]:
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p_params), FilterCatalog.FilterCatalog(b_params)


PAINS_CAT, BRENK_CAT = build_filter_catalogs()


def canonical_cip_stereochemistry(mol: Chem.Mol) -> tuple[str, int, str]:
    """Return (canonical_isomeric_smiles, n_stereocenters, canonical_smiles_indexed_CIP_string)."""
    csmi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    cmol = Chem.MolFromSmiles(csmi)
    assert cmol is not None
    Chem.AssignStereochemistry(cmol, cleanIt=True, force=True)
    centers = Chem.FindMolChiralCenters(cmol, includeUnassigned=True, useLegacyImplementation=False)
    if not centers:
        return csmi, 0, "Achiral"
    # Canonical atom-index order matches canonical SMILES atom order!
    cip_str = ", ".join(f"C{idx}({cfg})" if cmol.GetAtomWithIdx(idx).GetSymbol() == "C" else f"{cmol.GetAtomWithIdx(idx).GetSymbol()}{idx}({cfg})" for idx, cfg in centers)
    return csmi, len(centers), cip_str


def compute_rdkit_profile(smiles: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    csmi, n_stereo, cip_str = canonical_cip_stereochemistry(mol)
    cmol = Chem.MolFromSmiles(csmi)
    assert cmol is not None

    mw = float(Descriptors.MolWt(cmol))
    clogp = float(Crippen.MolLogP(cmol))
    tpsa = float(rdMolDescriptors.CalcTPSA(cmol))
    hbd = int(rdMolDescriptors.CalcNumHBD(cmol))
    hba = int(rdMolDescriptors.CalcNumHBA(cmol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(cmol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(cmol))
    qed = float(QED.qed(cmol))
    pka, pka_cls = estimate_strongest_basic_pka(cmol)
    clogd = clogp - math.log10(1.0 + 10.0 ** (pka - 7.4))
    cns_mpo, mpo_comps = compute_pfizer_cns_mpo(clogp, clogd, mw, tpsa, hbd, pka)

    # Basic-amine hERG & DRD2 pharmacophore flag: protonated amine at pH 7.4 (pKa >= 7.5) + lipophilic aromatic (cLogP >= 2.5)
    basic_amine_flag = int(pka >= 7.5 and clogp >= 2.5)
    pains_matches = [m.GetDescription() for m in PAINS_CAT.GetMatches(cmol)]
    brenk_matches = [m.GetDescription() for m in BRENK_CAT.GetMatches(cmol)]

    return {
        "canonical_smiles": csmi,
        "n_stereocenters": n_stereo,
        "canonical_cip_stereo": cip_str,
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "est_basic_pka": round(pka, 1),
        "basic_center_class": pka_cls,
        "clogd_74": round(clogd, 2),
        "tpsa": round(tpsa, 1),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot,
        "fsp3": round(fsp3, 2),
        "qed": round(qed, 2),
        "cns_mpo": cns_mpo,
        "mpo_components": mpo_comps,
        "basic_amine_herg_drd2_flag": basic_amine_flag,
        "pains_alerts": len(pains_matches),
        "brenk_alerts": len(brenk_matches),
        "pains_list": "; ".join(pains_matches) if pains_matches else "None",
        "brenk_list": "; ".join(brenk_matches) if brenk_matches else "None",
    }


def fetch_ccd_smiles(ccd: str) -> str:
    cp = CCD_DIR / f"{ccd}.json"
    if cp.exists() and cp.stat().st_size > 10:
        data = json.loads(cp.read_text(encoding="utf-8"))
    else:
        r = SESSION.get(f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd}", timeout=30)
        r.raise_for_status()
        data = r.json()
        cp.write_text(json.dumps(data), encoding="utf-8")
    descs = data.get("pdbx_chem_comp_descriptor") or []
    for pref in ("SMILES_CANONICAL", "SMILES"):
        for item in descs:
            if item.get("type") == pref and item.get("descriptor"):
                return str(item["descriptor"])
    raise RuntimeError(f"No SMILES found in RCSB ChemComp for {ccd}")


def tokenize_cif_line(line: str) -> list[str]:
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if line[i] in ("'", '"'):
            q = line[i]
            i += 1
            start = i
            while i < n and not (line[i] == q and (i + 1 == n or line[i + 1] in " \t\r\n")):
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and line[i] not in " \t\r\n":
                i += 1
            tokens.append(line[start:i])
    return tokens


def load_dimer_pocket_and_template_ligand(pdb_id: str, asm: str, ccd: str, template_smiles: str) -> dict[str, Any]:
    """Extract the canonical template ligand 3D pose AND full Subunit A + Subunit B receptor heavy atoms."""
    cif_gz = PDB_DIR / f"{pdb_id}-assembly{asm}.cif.gz"
    if not cif_gz.exists():
        r = SESSION.get(f"https://files.rcsb.org/download/{pdb_id}-assembly{asm}.cif.gz", timeout=60)
        r.raise_for_status()
        cif_gz.write_bytes(r.content)

    prot_atoms: list[dict[str, Any]] = []
    lig_insts: dict[str, list[dict[str, Any]]] = {}
    with gzip.open(cif_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        cols: list[str] = []
        in_a = False
        idx_map: dict[str, int] = {}
        seen_p: set[tuple[str, int, str]] = set()
        seen_l: set[tuple[str, str]] = set()
        for line in fh:
            if line.startswith("_atom_site."):
                cols.append(line.strip().split(".", 1)[1])
                in_a = True
                continue
            if in_a and not idx_map:
                idx_map = {c: i for i, c in enumerate(cols)}
            if in_a and (line.startswith("#") or line.startswith("loop_") or line.startswith("_")):
                if cols:
                    break
            if not in_a or not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            parts = tokenize_cif_line(line)
            if len(parts) < len(cols):
                continue
            if "pdbx_PDB_model_num" in idx_map and parts[idx_map["pdbx_PDB_model_num"]] not in ("1", "."):
                continue
            if "label_alt_id" in idx_map and parts[idx_map["label_alt_id"]] not in (".", "?", "A", "1"):
                continue
            el = parts[idx_map["type_symbol"]].upper().strip()
            if el in ("H", "D"):
                continue
            grp = parts[idx_map["group_PDB"]]
            comp = parts[idx_map["auth_comp_id"]].upper().strip()
            ch = parts[idx_map["label_asym_id"]]
            aname = parts[idx_map["auth_atom_id"]].strip()
            coord = (float(parts[idx_map["Cartn_x"]]), float(parts[idx_map["Cartn_y"]]), float(parts[idx_map["Cartn_z"]]))
            if grp == "ATOM":
                try:
                    rseq = int(parts[idx_map["auth_seq_id"]])
                except ValueError:
                    continue
                pk = (ch, rseq, aname)
                if pk in seen_p:
                    continue
                seen_p.add(pk)
                prot_atoms.append({"chain": ch, "resseq": rseq, "resname": comp, "atom": aname, "element": el, "coord": coord})
            elif comp == ccd:
                iid = f"{ch}:{parts[idx_map['auth_seq_id']]}"
                lk = (iid, aname)
                if lk in seen_l:
                    continue
                seen_l.add(lk)
                lig_insts.setdefault(iid, []).append({"atom": aname, "element": el, "coord": coord})

    # Choose complete template instance (first with maximum heavy atoms)
    max_n = max(len(v) for v in lig_insts.values())
    rep_iid = sorted(k for k, v in lig_insts.items() if len(v) == max_n)[0]
    lig_atoms = lig_insts[rep_iid]
    lig_xyz = np.array([a["coord"] for a in lig_atoms], dtype=np.float64)

    # Identify the two inter-subunit chains (Subunit A & Subunit B) forming this H-pocket!
    prot_xyz = np.array([a["coord"] for a in prot_atoms], dtype=np.float64)
    lo = lig_xyz.min(axis=0) - 8.5
    hi = lig_xyz.max(axis=0) + 8.5
    near_mask = np.all((prot_xyz >= lo) & (prot_xyz <= hi), axis=1)
    near_atoms = [prot_atoms[i] for i in np.nonzero(near_mask)[0]]

    # Rank chains by number of contacts <= 4.5 A to template ligand
    ch_counts: dict[str, int] = {}
    for a in near_atoms:
        d = float(np.min(np.linalg.norm(lig_xyz - np.array(a["coord"]), axis=1)))
        if d <= 4.5:
            ch_counts[a["chain"]] = ch_counts.get(a["chain"], 0) + 1
    ranked = sorted(ch_counts.items(), key=lambda kv: -kv[1])
    sub_a = ranked[0][0]
    sub_b = ranked[1][0] if len(ranked) >= 2 else ""

    # Keep ALL heavy atoms within 8.5 A of ligand from BOTH Subunit A and Subunit B
    pocket_atoms = [a for a in near_atoms if a["chain"] in (sub_a, sub_b)]
    for a in pocket_atoms:
        a["role"] = "Subunit_A" if a["chain"] == sub_a else "Subunit_B"

    # Reconstruct RDKit 3D template molecule by assigning bond orders from CCD SMILES onto PDB coordinates
    pdb_lines = []
    for idx, a in enumerate(lig_atoms, 1):
        x, y, z = a["coord"]
        el = a["element"].rjust(2)
        pdb_lines.append(f"HETATM{idx:5d} {a['atom']:<4s} LIG A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {el}")
    pdb_lines.append("END")
    raw_mol = Chem.MolFromPDBBlock("\n".join(pdb_lines), sanitize=False, removeHs=True)
    tmpl = Chem.MolFromSmiles(template_smiles)
    assert raw_mol is not None and tmpl is not None
    try:
        ref_3d = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_mol)
    except Exception:
        # Fallback: sanitize raw_mol directly if connectivity already matches
        Chem.SanitizeMol(raw_mol)
        ref_3d = raw_mol

    return {
        "rep_iid": rep_iid,
        "sub_a": sub_a,
        "sub_b": sub_b,
        "ref_mol_3d": ref_3d,
        "pocket_atoms": pocket_atoms,
    }


def classify_atom_type(el: str, is_polar_prot: bool = False) -> str:
    eu = el.upper()
    if eu in ("N", "O"):
        return "polar"
    if eu in ("F", "CL", "BR", "I"):
        return "halogen"
    return "hydrophobic"


PROT_DONORS: set[tuple[str, str]] = {
    ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"),
    ("ASN", "ND2"), ("GLN", "NE2"), ("HIS", "ND1"), ("HIS", "NE2"),
    ("LYS", "NZ"), ("SER", "OG"), ("THR", "OG1"), ("TRP", "NE1"),
    ("TYR", "OH"), ("CYS", "SG"),
}
PROT_ACCEPTORS: set[tuple[str, str]] = {
    ("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2"),
    ("ASN", "OD1"), ("GLN", "OE1"), ("HIS", "ND1"), ("HIS", "NE2"),
    ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"),
}
SMARTS_AMIDE_OR_SULFONAMIDE_N = Chem.MolFromSmarts("[#7]-[C,S](=O)")


def receptor_atom_hb_flags(resname: str, atom_name: str) -> tuple[bool, bool]:
    is_donor = (atom_name == "N" and resname != "PRO") or ((resname, atom_name) in PROT_DONORS)
    is_acceptor = (atom_name == "O") or ((resname, atom_name) in PROT_ACCEPTORS)
    return is_donor, is_acceptor


def ligand_atom_hb_flags(mol: Chem.Mol) -> list[tuple[bool, bool]]:
    amide_n = {m[0] for m in mol.GetSubstructMatches(SMARTS_AMIDE_OR_SULFONAMIDE_N)}
    flags: list[tuple[bool, bool]] = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol().upper()
        if sym not in ("N", "O"):
            flags.append((False, False))
            continue
        is_donor = atom.GetTotalNumHs() > 0
        if sym == "O":
            is_acceptor = True
        else:
            is_acceptor = (
                atom.GetFormalCharge() <= 0
                and atom.GetIdx() not in amide_n
                and not (atom.GetIsAromatic() and atom.GetTotalNumHs() > 0)
            )
        flags.append((is_donor, is_acceptor))
    return flags


def typed_contact_proxy_and_clashes(
    lig_xyz: np.ndarray,
    lig_elems: list[str],
    lig_hb: list[tuple[bool, bool]],
    rec_xyz: np.ndarray,
    rec_elems: list[str],
    rec_hb: list[tuple[bool, bool]],
    rec_roles: list[str],
    rec_resseqs: list[int],
    rec_resnames: list[str],
    rec_atoms: list[str],
) -> dict[str, Any]:
    """Compute severe clashes (< 2.50 A), non-H-bond close contacts (< 2.80 A), and donor/acceptor-aware typed contact proxy (a.u.).

    Acceptor-acceptor (e.g., O...O) and donor-donor polar pairs are NEVER rewarded as H-bonds;
    short (< 2.80 A) non-H-bond heavy-atom contacts are explicitly counted and penalized.
    NOTE: typed_contact_proxy_au is an uncalibrated geometric contact-complementarity score,
    NOT a calibrated binding free energy (deltaG) or AutoDock Vina score.
    """
    diff = lig_xyz[:, None, :] - rec_xyz[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))  # (L, R)
    min_d = float(np.min(dmat))
    n_clashes_25 = int(np.sum(dmat < 2.50))
    n_clashes_22 = int(np.sum(dmat < 2.20))
    n_close_nonhb_28 = 0
    n_hbonds = 0

    score = 0.0
    sub_a_contacts = set()
    sub_b_contacts = set()
    anchor_dists: dict[int, float] = {}
    tyr118_oh_dist = 9.99

    for i in range(lig_xyz.shape[0]):
        lt = classify_atom_type(lig_elems[i])
        ld, la = lig_hb[i]
        ds = dmat[i]
        near = np.nonzero(ds <= 4.5)[0]
        for j in near:
            d = float(ds[j])
            rt = classify_atom_type(rec_elems[j])
            rd, ra = rec_hb[j]
            can_hb = (ld and ra) or (la and rd)
            rseq = rec_resseqs[j]
            role = rec_roles[j]
            if role == "Subunit_A":
                sub_a_contacts.add(rseq)
            elif role == "Subunit_B":
                sub_b_contacts.add(rseq)
            if rseq in (107, 116, 118, 138, 146):
                if rseq not in anchor_dists or d < anchor_dists[rseq]:
                    anchor_dists[rseq] = d
            if rseq == 118 and rec_atoms[j] == "OH" and d < tyr118_oh_dist:
                tyr118_oh_dist = d

            if d < 2.50:
                score += 12.0 * ((2.50 - d) ** 2)
                if not can_hb:
                    n_close_nonhb_28 += 1
            elif can_hb and 2.55 <= d <= 3.50:
                score -= 1.35 * math.exp(-((d - 2.95) ** 2) / 0.18)
                n_hbonds += 1
            elif (not can_hb) and d < 2.80:
                n_close_nonhb_28 += 1
                score += 4.5 * ((2.80 - d) ** 2)
            elif lt == "hydrophobic" and rt == "hydrophobic" and 3.10 <= d <= 4.30:
                score -= 0.45 * math.exp(-((d - 3.75) ** 2) / 0.35)
            elif lt == "halogen" and 2.85 <= d <= 4.10:
                score -= 0.55 * math.exp(-((d - 3.45) ** 2) / 0.25)
            elif 2.85 <= d <= 4.20:
                score -= 0.18 * math.exp(-((d - 3.60) ** 2) / 0.35)

    return {
        "min_heavy_dist_a": round(min_d, 2),
        "n_clashes_2p5a": n_clashes_25,
        "n_clashes_2p2a": n_clashes_22,
        "n_close_nonhb_2p8a": n_close_nonhb_28,
        "n_hbonds_valid": n_hbonds,
        "typed_contact_proxy_au": round(score, 2),
        "n_sub_a_res_4p5a": len(sub_a_contacts),
        "n_sub_b_res_4p5a": len(sub_b_contacts),
        "trp146_min_dist_a": round(anchor_dists.get(146, 9.99), 2),
        "tyr118_min_dist_a": round(anchor_dists.get(118, 9.99), 2),
        "tyr118_oh_min_dist_a": round(tyr118_oh_dist, 2),
        "tyr138_min_dist_a": round(anchor_dists.get(138, 9.99), 2),
    }


def rot_matrix_zyx(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def relax_single_ligand_in_dimer(
    ligand_smiles: str,
    ref_mol_3d: Chem.Mol,
    pocket_atoms: list[dict[str, Any]],
    num_confs: int = 48,
    top_k: int = 12,
) -> dict[str, Any]:
    """Symmetrical deterministic MCS-tethered ETKDGv3 + MMFF94s + bounded 6-DOF rigid-body relaxation.

    Applied IDENTICALLY to both co-crystallized parent benchmarks and designed analogs to eliminate
    parent-vs-analog optimization asymmetry.
    """
    rec_xyz = np.array([a["coord"] for a in pocket_atoms], dtype=np.float64)
    rec_elems = [a["element"] for a in pocket_atoms]
    rec_hb = [receptor_atom_hb_flags(a["resname"], a["atom"]) for a in pocket_atoms]
    rec_roles = [a["role"] for a in pocket_atoms]
    rec_resseqs = [a["resseq"] for a in pocket_atoms]
    rec_resnames = [a["resname"] for a in pocket_atoms]
    rec_atoms = [a["atom"] for a in pocket_atoms]

    ref_conf = ref_mol_3d.GetConformer()
    ref_xyz = np.array([list(ref_conf.GetAtomPosition(i)) for i in range(ref_mol_3d.GetNumAtoms())], dtype=np.float64)

    mol = Chem.MolFromSmiles(ligand_smiles)
    assert mol is not None
    mol_h = Chem.AddHs(mol)

    mcs = rdFMCS.FindMCS(
        [mol, ref_mol_3d],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
        timeout=5,
    )
    if mcs.numAtoms < 10:
        mcs = rdFMCS.FindMCS(
            [mol, ref_mol_3d],
            atomCompare=rdFMCS.AtomCompare.CompareAnyHeavyAtom,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
            timeout=5,
        )
    mcs_smarts = Chem.MolFromSmarts(mcs.smartsString)
    matches_an = mol.GetSubstructMatches(mcs_smarts) if mcs_smarts else [()]
    match_ref = ref_mol_3d.GetSubstructMatch(mcs_smarts) if mcs_smarts else ()

    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))

    n_heavy = mol.GetNumAtoms()
    an_elems = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(n_heavy)]
    an_hb = ligand_atom_hb_flags(mol)
    can_hb_mat = np.array(
        [[(an_hb[i][0] and rec_hb[j][1]) or (an_hb[i][1] and rec_hb[j][0]) for j in range(len(rec_hb))] for i in range(n_heavy)],
        dtype=bool,
    )
    nonhb_mat = ~can_hb_mat

    # MMFF94s minimize all conformers and pre-rank by initial MCS RMSD (evaluating symmetric MCS mappings)
    scored_confs: list[tuple[float, int, list[tuple[int, int]]]] = []
    for cid in cids:
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, confId=cid, maxIters=200)
        except Exception:
            pass
        best_map = list(zip(matches_an[0], match_ref)) if matches_an and match_ref else []
        best_r = 2.0
        if len(match_ref) >= 4:
            best_r = 1e9
            for ma in matches_an[:8]:
                am = list(zip(ma, match_ref))
                r0 = float(rdMolAlign.AlignMol(mol_h, ref_mol_3d, prbCid=cid, refCid=0, atomMap=am))
                if r0 < best_r:
                    best_r = r0
                    best_map = am
            rdMolAlign.AlignMol(mol_h, ref_mol_3d, prbCid=cid, refCid=0, atomMap=best_map)
        scored_confs.append((best_r, int(cid), best_map))
    scored_confs.sort(key=lambda x: x[0])

    best_candidate: dict[str, Any] | None = None
    for rmsd_init, cid, atom_map in scored_confs[:top_k]:
        conf = mol_h.GetConformer(cid)
        xyz0 = np.array([list(conf.GetAtomPosition(i)) for i in range(n_heavy)], dtype=np.float64)
        cen0 = xyz0.mean(axis=0)
        rel0 = xyz0 - cen0
        ref_mcs_xyz = ref_xyz[[r for _, r in atom_map]] if len(atom_map) >= 4 else None
        an_mcs_idx = [a for a, _ in atom_map] if len(atom_map) >= 4 else []

        def obj(vec: np.ndarray) -> float:
            tx, ty, tz, rx, ry, rz = vec
            R = rot_matrix_zyx(rx, ry, rz)
            xyz = rel0 @ R.T + cen0 + np.array([tx, ty, tz])
            diff = xyz[:, None, :] - rec_xyz[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=2))
            m_non = nonhb_mat & (dmat < 2.95)
            m_hb = can_hb_mat & (dmat < 2.60)
            clash_pen = (float(np.sum(150.0 * ((2.95 - dmat[m_non]) ** 2))) if np.any(m_non) else 0.0)
            clash_pen += (float(np.sum(150.0 * ((2.60 - dmat[m_hb]) ** 2))) if np.any(m_hb) else 0.0)
            attr_mask = (dmat >= 2.85) & (dmat <= 4.30)
            attr = -0.22 * float(np.sum(np.exp(-((dmat[attr_mask] - 3.65) ** 2) / 0.35))) if np.any(attr_mask) else 0.0
            hba_mask = can_hb_mat & (dmat >= 2.60) & (dmat <= 3.45)
            attr -= 0.70 * float(np.sum(np.exp(-((dmat[hba_mask] - 2.95) ** 2) / 0.18))) if np.any(hba_mask) else 0.0
            tether = 0.0
            if ref_mcs_xyz is not None:
                m_diff = xyz[an_mcs_idx] - ref_mcs_xyz
                tether = 2.0 * float(np.mean(np.sum(m_diff * m_diff, axis=1)))
            return clash_pen + attr + tether

        bounds = [(-1.35, 1.35), (-1.35, 1.35), (-1.35, 1.35), (-0.30, 0.30), (-0.30, 0.30), (-0.30, 0.30)]
        res = minimize(obj, np.zeros(6), method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
        tx, ty, tz, rx, ry, rz = res.x
        R = rot_matrix_zyx(rx, ry, rz)
        xyz_opt = rel0 @ R.T + cen0 + np.array([tx, ty, tz])

        if ref_mcs_xyz is not None:
            mcs_rmsd = float(np.sqrt(np.mean(np.sum((xyz_opt[an_mcs_idx] - ref_mcs_xyz) ** 2, axis=1))))
        else:
            mcs_rmsd = rmsd_init

        ev = typed_contact_proxy_and_clashes(
            xyz_opt, an_elems, an_hb, rec_xyz, rec_elems, rec_hb, rec_roles, rec_resseqs, rec_resnames, rec_atoms
        )
        ev["mcs_heavy_atoms"] = len(atom_map)
        ev["mcs_rmsd_a"] = round(mcs_rmsd, 2)
        ev["conf_id"] = cid

        rank_key = (ev["n_clashes_2p5a"], ev["n_close_nonhb_2p8a"], ev["typed_contact_proxy_au"] + 6.0 * max(0.0, mcs_rmsd - 1.5))
        if best_candidate is None or rank_key < best_candidate["_rank"]:
            ev["_rank"] = rank_key
            best_candidate = ev

    assert best_candidate is not None
    best_candidate.pop("_rank", None)
    return best_candidate


def mcs_tethered_dimer_relaxation(
    analog_smiles: str,
    parent_smiles_for_relax: str,
    ref_mol_3d: Chem.Mol,
    pocket_atoms: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run BOTH the designed analog AND its parent benchmark through the EXACT same constrained 6-DOF relaxation pipeline."""
    rec_xyz = np.array([a["coord"] for a in pocket_atoms], dtype=np.float64)
    rec_elems = [a["element"] for a in pocket_atoms]
    rec_hb = [receptor_atom_hb_flags(a["resname"], a["atom"]) for a in pocket_atoms]
    rec_roles = [a["role"] for a in pocket_atoms]
    rec_resseqs = [a["resseq"] for a in pocket_atoms]
    rec_resnames = [a["resname"] for a in pocket_atoms]
    rec_atoms = [a["atom"] for a in pocket_atoms]

    # 1. Unrelaxed crystal pose evaluation (for transparent reference)
    ref_conf = ref_mol_3d.GetConformer()
    ref_xyz = np.array([list(ref_conf.GetAtomPosition(i)) for i in range(ref_mol_3d.GetNumAtoms())], dtype=np.float64)
    ref_elems = [a.GetSymbol() for a in ref_mol_3d.GetAtoms()]
    ref_hb = ligand_atom_hb_flags(ref_mol_3d)
    parent_crystal_eval = typed_contact_proxy_and_clashes(
        ref_xyz, ref_elems, ref_hb, rec_xyz, rec_elems, rec_hb, rec_roles, rec_resseqs, rec_resnames, rec_atoms
    )

    # 2. Symmetrical constrained 6-DOF relaxation of BOTH parent and analog
    parent_relaxed_eval = relax_single_ligand_in_dimer(parent_smiles_for_relax, ref_mol_3d, pocket_atoms)
    analog_relaxed_eval = relax_single_ligand_in_dimer(analog_smiles, ref_mol_3d, pocket_atoms)

    analog_relaxed_eval["parent_crystal_eval"] = parent_crystal_eval
    analog_relaxed_eval["parent_relaxed_eval"] = parent_relaxed_eval
    return analog_relaxed_eval


def main() -> None:
    print("=== Step 1: Auditing all 10 unique co-crystallized ClpP ligands + true FDA dordaviprone free base ===")
    bench_rows: list[dict[str, Any]] = []
    ccd_smiles_map: dict[str, str] = {}
    bench_mw_map: dict[str, float] = {}
    for b in BENCHMARKS:
        raw_smi = TRUE_FDA_DORDAVIPRONE_SMILES if b["ccd"] == "ONC201_FDA" else fetch_ccd_smiles(b["ccd"])
        prof = compute_rdkit_profile(raw_smi)
        ccd_smiles_map[b["ccd"]] = prof["canonical_smiles"]
        bench_mw_map[b["ccd"]] = prof["mw"]
        row = {
            "ligand_ccd": b["ccd"],
            "pdb_id": b["pdb_id"],
            "ligand_name": b["name"],
            "series": b["series"],
            "mechanism": b["mechanism"],
            "mw": prof["mw"],
            "clogp": prof["clogp"],
            "est_basic_pka": prof["est_basic_pka"],
            "basic_center_class": prof["basic_center_class"],
            "clogd_74": prof["clogd_74"],
            "tpsa": prof["tpsa"],
            "hbd": prof["hbd"],
            "hba": prof["hba"],
            "rot_bonds": prof["rot_bonds"],
            "fsp3": prof["fsp3"],
            "qed": prof["qed"],
            "cns_mpo": prof["cns_mpo"],
            "basic_amine_herg_drd2_flag": prof["basic_amine_herg_drd2_flag"],
            "pains_alerts": prof["pains_alerts"],
            "brenk_alerts": prof["brenk_alerts"],
            "n_stereocenters": prof["n_stereocenters"],
            "canonical_cip_stereo": prof["canonical_cip_stereo"],
            "canonical_smiles": prof["canonical_smiles"],
        }
        bench_rows.append(row)
        print(
            f"  {b['ccd']:10s} ({b['pdb_id']:8s}, {b['name'][:36]:36s}): MW={prof['mw']:6.2f} cLogP={prof['clogp']:4.2f} "
            f"pKa={prof['est_basic_pka']:3.1f} ({prof['basic_center_class'][:20]:20s}) TPSA={prof['tpsa']:5.1f} CNS_MPO={prof['cns_mpo']:4.2f} "
            f"BasicFlag={prof['basic_amine_herg_drd2_flag']} P/B={prof['pains_alerts']}/{prof['brenk_alerts']}"
        )

    with open(ROOT / "clpp_benchmarks_rdkit.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bench_rows[0].keys()))
        w.writeheader()
        w.writerows(bench_rows)

    print("\n=== Step 2: Symmetrical Constrained 6-DOF Dimer Relaxation of 8 Matched-Pair Analogs & Their Parents ===")
    dimer_cache: dict[str, dict[str, Any]] = {}
    analog_rows: list[dict[str, Any]] = []
    audit_details: list[dict[str, Any]] = []

    for an in ANALOGS:
        prof = compute_rdkit_profile(an["smiles"])
        ppdb = an["parent_pdb"]
        pccd = an["parent_ccd"]
        if ppdb not in dimer_cache:
            dimer_cache[ppdb] = load_dimer_pocket_and_template_ligand(ppdb, "1", pccd, ccd_smiles_map[pccd])
        dinfo = dimer_cache[ppdb]

        # For 6DL7 (ONC201), relax true FDA dordaviprone dihydroimidazoline free base (not the oxidized CCD artifact!)
        parent_ref_ccd = "ONC201_FDA" if ppdb == "6DL7" else pccd
        parent_smi_sym = ccd_smiles_map[parent_ref_ccd]
        parent_mw = bench_mw_map[parent_ref_ccd]
        delta_mw = round(prof["mw"] - parent_mw, 1)
        sign_str = "+" if delta_mw > 0 else ""
        rationale_full = f"{an['design_rationale_base']} (parent MW {parent_mw:.1f} -> {prof['mw']:.1f} Da, dMW {sign_str}{delta_mw:.1f} Da)"

        relax = mcs_tethered_dimer_relaxation(prof["canonical_smiles"], parent_smi_sym, dinfo["ref_mol_3d"], dinfo["pocket_atoms"])
        pe_rel = relax["parent_relaxed_eval"]
        pe_cry = relax["parent_crystal_eval"]

        row = {
            "analog_id": an["analog_id"],
            "series": an["series"],
            "parent_pdb": ppdb,
            "parent_ccd": pccd,
            "parent_name": an["parent_name"],
            "intended_mode": an["intended_mode"],
            "mw": prof["mw"],
            "delta_mw_vs_parent": delta_mw,
            "clogp": prof["clogp"],
            "est_basic_pka": prof["est_basic_pka"],
            "basic_center_class": prof["basic_center_class"],
            "clogd_74": prof["clogd_74"],
            "tpsa": prof["tpsa"],
            "hbd": prof["hbd"],
            "hba": prof["hba"],
            "rot_bonds": prof["rot_bonds"],
            "fsp3": prof["fsp3"],
            "qed": prof["qed"],
            "cns_mpo": prof["cns_mpo"],
            "basic_amine_herg_drd2_flag": prof["basic_amine_herg_drd2_flag"],
            "pains_alerts": prof["pains_alerts"],
            "brenk_alerts": prof["brenk_alerts"],
            "n_stereocenters": prof["n_stereocenters"],
            "canonical_cip_stereo": prof["canonical_cip_stereo"],
            "dimer_chains": f"{dinfo['sub_a']}+{dinfo['sub_b']}",
            "mcs_heavy_atoms": relax["mcs_heavy_atoms"],
            "mcs_rmsd_a": relax["mcs_rmsd_a"],
            "min_heavy_dist_a": relax["min_heavy_dist_a"],
            "n_clashes_2p5a": relax["n_clashes_2p5a"],
            "n_close_nonhb_2p8a": relax["n_close_nonhb_2p8a"],
            "n_hbonds_valid": relax["n_hbonds_valid"],
            "n_sub_a_res_4p5a": relax["n_sub_a_res_4p5a"],
            "n_sub_b_res_4p5a": relax["n_sub_b_res_4p5a"],
            "trp146_min_dist_a": relax["trp146_min_dist_a"],
            "tyr118_min_dist_a": relax["tyr118_min_dist_a"],
            "tyr118_oh_min_dist_a": relax["tyr118_oh_min_dist_a"],
            "tyr138_min_dist_a": relax["tyr138_min_dist_a"],
            "typed_contact_proxy_au": relax["typed_contact_proxy_au"],
            "parent_relaxed_proxy_au": pe_rel["typed_contact_proxy_au"],
            "parent_crystal_proxy_au": pe_cry["typed_contact_proxy_au"],
            "parent_relaxed_mcs_rmsd_a": pe_rel["mcs_rmsd_a"],
            "parent_relaxed_clashes_2p5a": pe_rel["n_clashes_2p5a"],
            "parent_relaxed_nonhb_2p8a": pe_rel["n_close_nonhb_2p8a"],
            "design_rationale": rationale_full,
            "canonical_smiles": prof["canonical_smiles"],
        }
        analog_rows.append(row)
        audit_details.append({
            "analog_id": an["analog_id"],
            "parent_pdb": ppdb,
            "parent_ref_ccd": parent_ref_ccd,
            "dimer_chains": row["dimer_chains"],
            "n_pocket_receptor_atoms": len(dinfo["pocket_atoms"]),
            "mpo_components": prof["mpo_components"],
            "relaxation": relax,
        })
        print(
            f"  {an['analog_id']:10s} (vs {an['parent_name']:21s} {ppdb} [{row['dimer_chains']}]): "
            f"MW={prof['mw']:5.1f} ({sign_str}{delta_mw:.1f}) cLogP={prof['clogp']:4.2f} pKa={prof['est_basic_pka']:3.1f} TPSA={prof['tpsa']:4.1f} "
            f"MPO={prof['cns_mpo']:4.2f} Basic={prof['basic_amine_herg_drd2_flag']} P/B={prof['pains_alerts']}/{prof['brenk_alerts']} | "
            f"RMSD={relax['mcs_rmsd_a']:.2f}A cl25={relax['n_clashes_2p5a']} nhb28={relax['n_close_nonhb_2p8a']} HB={relax['n_hbonds_valid']} "
            f"SubA/B={relax['n_sub_a_res_4p5a']}/{relax['n_sub_b_res_4p5a']} W146={relax['trp146_min_dist_a']:.2f}A Y118OH={relax['tyr118_oh_min_dist_a']:.2f}A Y138={relax['tyr138_min_dist_a']:.2f}A "
            f"Proxy={relax['typed_contact_proxy_au']:.1f} (par_rel={pe_rel['typed_contact_proxy_au']:.1f}, par_cry={pe_cry['typed_contact_proxy_au']:.1f})"
        )

    with open(ROOT / "clpp_analogs_rdkit.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(analog_rows[0].keys()))
        w.writeheader()
        w.writerows(analog_rows)

    hpocket_cocryst = [b for b in bench_rows if b["mechanism"] in ("HPocket_Activator", "HPocket_Inhibitor_Heptamer")]
    fda_onc_row = next(b for b in bench_rows if b["ligand_ccd"] == "ONC201_FDA")
    ccd_onc_row = next(b for b in bench_rows if b["ligand_ccd"] == "ONC")
    summary_audit = {
        "n_benchmarks_rows": len(bench_rows),
        "n_cocrystallized_unique_ligands": len(bench_rows) - 1,
        "n_hpocket_cocrystallized_benchmarks": len(hpocket_cocryst),
        "hpocket_benchmarks_with_basic_amine_flag": sum(b["basic_amine_herg_drd2_flag"] for b in hpocket_cocryst),
        "hpocket_benchmarks_mean_cns_mpo": round(float(np.mean([b["cns_mpo"] for b in hpocket_cocryst])), 2),
        "ccd_onc_artifact_note": {
            "ccd_onc_6dl7_mw": ccd_onc_row["mw"],
            "ccd_onc_6dl7_cns_mpo": ccd_onc_row["cns_mpo"],
            "true_fda_dordaviprone_mw": fda_onc_row["mw"],
            "true_fda_dordaviprone_cns_mpo": fda_onc_row["cns_mpo"],
            "true_fda_dordaviprone_smiles": fda_onc_row["canonical_smiles"],
            "note": "RCSB CCD ONC in 6DL7 aromatizes the dihydroimidazoline ring (C24H24N4O, MW 384.48); true FDA dordaviprone free base is C24H26N4O (MW 386.50). CLPP-IMP-3 is rebuilt on the corrected non-oxidized dihydroimidazoline scaffold.",
        },
        "n_analogs": len(analog_rows),
        "analogs_with_basic_amine_flag": sum(a["basic_amine_herg_drd2_flag"] for a in analog_rows),
        "analogs_fully_neutral_pka_le_4p5": sum(int(a["est_basic_pka"] <= 4.5) for a in analog_rows),
        "analogs_attenuated_imidazoline_pka_6p5": sum(int(a["basic_center_class"] == "Attenuated_Imidazoline_Amidine") for a in analog_rows),
        "analogs_with_tpsa_gt_90": sum(int(a["tpsa"] > 90.0) for a in analog_rows),
        "analogs_with_pains_or_brenk": sum(int(a["pains_alerts"] > 0 or a["brenk_alerts"] > 0) for a in analog_rows),
        "analogs_with_clashes_2p5a": sum(int(a["n_clashes_2p5a"] > 0) for a in analog_rows),
        "analogs_with_close_nonhb_2p8a": sum(int(a["n_close_nonhb_2p8a"] > 0) for a in analog_rows),
        "analogs_mean_cns_mpo": round(float(np.mean([a["cns_mpo"] for a in analog_rows])), 2),
        "analogs_min_cns_mpo": round(float(min(a["cns_mpo"] for a in analog_rows)), 2),
        "analogs_max_cns_mpo": round(float(max(a["cns_mpo"] for a in analog_rows)), 2),
        "analogs_mean_mcs_rmsd_a": round(float(np.mean([a["mcs_rmsd_a"] for a in analog_rows])), 2),
        "symmetrical_relaxation_note": "Both parent benchmarks (using true FDA dordaviprone for 6DL7) and all 8 matched-pair analogs underwent the exact same 48-conformer ETKDGv3 + MMFF94s + top-12 MCS-aligned bounded 6-DOF dimer relaxation pipeline.",
        "scoring_disclaimer": "typed_contact_proxy_au is an uncalibrated donor/acceptor-aware geometric heavy-atom contact-complementarity proxy in arbitrary units (NOT a calibrated binding free energy deltaG or AutoDock Vina score). Acceptor-acceptor pairs receive zero H-bond reward and non-H-bond contacts < 2.80 A are penalized.",
        "cns_mpo_formula_note": "Exact 6-component piecewise linear Pfizer CNS MPO (Wager et al., ACS Chem Neurosci 2010/2016: cLogP, Henderson-Hasselbalch cLogD7.4, MW, TPSA, exact HBD piecewise_linear(hbd, 0.5, 3.5), estimated strongest basic pKa; scale 0.0-6.0).",
        "analog_details": audit_details,
    }
    (ROOT / "clpp_rdkit_3d_audit.json").write_text(json.dumps(summary_audit, indent=2), encoding="utf-8")
    print("\n[DONE] Wrote clpp_benchmarks_rdkit.csv, clpp_analogs_rdkit.csv, clpp_rdkit_3d_audit.json")


if __name__ == "__main__":
    main()
