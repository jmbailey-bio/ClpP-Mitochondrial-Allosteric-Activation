#!/usr/bin/env python3
"""Human Mitochondrial ClpP (UniProt Q16740) 16-Structure Allosteric H-Pocket SASA,
Oligomeric Gating, Cross-Species Conservation, and Live ClinVar 3D Forensics.

Portable, zero-hardcoded-path structural bioinformatics pipeline analyzing 16 live
RCSB PDB structures of human mitochondrial ClpP (1.90-3.40 A):
  - Active-Site Peptide-Mimic & Apo/Mutant States (4): 1TG6 (WT active-site FME
    peptide-mimic reference, +56 Q16740 numbering), 9DW1 (cryo-EM WT apo heptamer),
    9XYJ (V62A apo heptamer), 9PN7 (Perrault C144R apo).
  - Endogenous ClpX-Engaged & Orthosteric Cross-Talk (2): 9DW0 (human ClpX-bound
    catalytic-null S153A ClpP tetradecamer without chamber substrate), 9DW3
    (orthosteric bortezomib BO2 at catalytic Ser153).
  - Imipridone & 2026 H-Pocket Modulators (6): 6DL7 (ONC201/dordaviprone ONC),
    7UVR (WT + TR-65 PJF), 9PNC (Perrault C144R rescued by TR-65 PJF),
    7UVU (TR-107 OY9), 9Z3C (piperazinone DA29 A1CZ5), 9XYH (quinazolinone allosteric
    inhibitor OICR-18704 A1CRQ trapping the sub-stoichiometric heptameric state).
  - Non-Imipridone / Next-Gen H-Pocket Activators (4): 9KUF (CLPP-2068 A1EG3),
    8HGK (ZK53 ZLL), 7WH5 (ZG180 9DF), 8YLB (agonist compound 1 A1LZA).

Key Physical & Statistical Methods:
  1. Biological-assembly mmCIF parsing (full 7-mer or 14-mer oligomer) with exact
     Voronoi-additive 160-point Fibonacci Shrake-Rupley SASA (+ 960-point convergence
     verification) partitioning every ligand's buried surface area (BSA) into
     Subunit A (principal), Subunit B (adjacent inter-subunit partner within the same
     7-mer ring), and Other chains (verifying zero opposing-ring truncation for H-pockets),
     paired with monomer-only vs full-oligomer SASA ablation.
  2. Quantitative oligomeric gating metrics across all 16 assemblies: universal core
     C-alpha RMSD vs 1TG6 (154 common residues), catalytic triad geometry (Ser153 OG-
     His178 NE2, His178 ND1-Asp227 OD1/OD2, and structure-wide triad C-alpha mean &
     range), axial entrance collar diameter (universal Q16740 Ile75 ring; inner collar
     Ile75/Tyr76/Ser77) + resolved N-terminal gate (residues 57-74) occupancy & minimum
     pore diameter, handle-region (residues 180-204) ordering & inter-ring height, C144R
     rescue deltas (9PN7 vs 9PNC vs 7UVR, including gate disorder 9.0 -> 0.9), and
     heptameric inhibitor (9XYH) vs tetradecameric activator H-pocket comparison.
  3. Motif-anchored 6-species ClpP ortholog conservation (Human Q16740 vs Mouse O88696,
     E. coli P0A6G7, S. aureus Q2G036, M. tuberculosis ClpP1 P9WPC5, B. subtilis P80244)
     fetched live from EBI Proteins / UniProt / NCBI Swiss-Prot.
  4. Live NCBI ClinVar CLPP single-gene missense variant audit (Perrault syndrome 3 +
     VUS + Benign/LB) mapped onto the 3D ClpP oligomer with variant-level and unique-
     residue-level Mann-Whitney U and Fisher exact (5 A & 8 A) clustering tests.

Outputs:
  - clpp_sasa_summary.csv
  - clpp_pocket_contacts.csv
  - clpp_conservation.csv
  - clpp_clinvar_3d.csv
  - clpp_forensics_audit.json

Run via:
  uv run --python 3.12 --with numpy --with scipy --with requests pdb_clpp_allosteric_sasa.py
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
API_DIR = CACHE_DIR / "api"
PDB_DIR.mkdir(parents=True, exist_ok=True)
API_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ClpP-Mitochondrial-Allosteric-Activation/1.0 (academic-research)"})

# Standard van der Waals radii (Bondi / Shrake-Rupley heavy-atom set, Angstroms)
VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SE": 1.90,
}

PROBE_RADIUS = 1.40

# 16-structure human mitochondrial ClpP corpus (UniProt Q16740)
# (pdb_id, assembly_id, seq_offset, category, mod_class, ligand_ccd, ligand_name, mutation_tag)
STRUCTURES: list[dict[str, Any]] = [
    {"pdb_id": "1TG6", "asm": "2", "offset": 56, "group": "ActiveSite_Ref", "mod_class": "ActiveSite_PeptideMimic", "ligand_ccd": "FME", "ligand_name": "N-Formylmethionine (FME)", "mutation": "WT"},
    {"pdb_id": "9DW1", "asm": "1", "offset": 0, "group": "Apo_Ref_Mutant", "mod_class": "Apo_Heptamer", "ligand_ccd": "NONE", "ligand_name": "None (WT Apo Heptamer)", "mutation": "WT"},
    {"pdb_id": "9XYJ", "asm": "1", "offset": 0, "group": "Apo_Ref_Mutant", "mod_class": "Apo_Mutant_Heptamer", "ligand_ccd": "NONE", "ligand_name": "None (V62A Apo Heptamer)", "mutation": "V62A"},
    {"pdb_id": "9PN7", "asm": "1", "offset": 0, "group": "Apo_Ref_Mutant", "mod_class": "Apo_Perrault_Mutant", "ligand_ccd": "NONE", "ligand_name": "None (C144R Perrault Apo)", "mutation": "C144R"},
    {"pdb_id": "9DW0", "asm": "1", "offset": 0, "group": "ClpX_Orthosteric", "mod_class": "Endogenous_ClpX_Bound", "ligand_ccd": "NONE", "ligand_name": "Endogenous hClpX-Bound (S153A, no substrate)", "mutation": "S153A"},
    {"pdb_id": "9DW3", "asm": "1", "offset": 0, "group": "ClpX_Orthosteric", "mod_class": "Orthosteric_ActiveSite", "ligand_ccd": "BO2", "ligand_name": "Bortezomib (BO2)", "mutation": "WT"},
    {"pdb_id": "6DL7", "asm": "1", "offset": 0, "group": "Imipridone_2026", "mod_class": "HPocket_Activator", "ligand_ccd": "ONC", "ligand_name": "ONC201 / Dordaviprone", "mutation": "WT"},
    {"pdb_id": "7UVR", "asm": "1", "offset": 0, "group": "Imipridone_2026", "mod_class": "HPocket_Activator", "ligand_ccd": "PJF", "ligand_name": "TR-65", "mutation": "WT"},
    {"pdb_id": "9PNC", "asm": "1", "offset": 0, "group": "Imipridone_2026", "mod_class": "HPocket_Activator_Rescue", "ligand_ccd": "PJF", "ligand_name": "TR-65 (C144R Rescue)", "mutation": "C144R"},
    {"pdb_id": "7UVU", "asm": "1", "offset": 0, "group": "Imipridone_2026", "mod_class": "HPocket_Activator", "ligand_ccd": "OY9", "ligand_name": "TR-107", "mutation": "WT"},
    {"pdb_id": "9Z3C", "asm": "1", "offset": 0, "group": "Imipridone_2026", "mod_class": "HPocket_Activator", "ligand_ccd": "A1CZ5", "ligand_name": "DA29 (Cmpd 26)", "mutation": "WT"},
    {"pdb_id": "9XYH", "asm": "1", "offset": 0, "group": "Imipridone_2026", "mod_class": "HPocket_Inhibitor_Heptamer", "ligand_ccd": "A1CRQ", "ligand_name": "OICR-18704", "mutation": "WT"},
    {"pdb_id": "9KUF", "asm": "1", "offset": 0, "group": "NonImipridone_NextGen", "mod_class": "HPocket_Activator", "ligand_ccd": "A1EG3", "ligand_name": "CLPP-2068", "mutation": "WT"},
    {"pdb_id": "8HGK", "asm": "1", "offset": 0, "group": "NonImipridone_NextGen", "mod_class": "HPocket_Activator", "ligand_ccd": "ZLL", "ligand_name": "ZK53", "mutation": "WT"},
    {"pdb_id": "7WH5", "asm": "1", "offset": 0, "group": "NonImipridone_NextGen", "mod_class": "HPocket_Activator", "ligand_ccd": "9DF", "ligand_name": "ZG180", "mutation": "WT"},
    {"pdb_id": "8YLB", "asm": "1", "offset": 0, "group": "NonImipridone_NextGen", "mod_class": "HPocket_Activator", "ligand_ccd": "A1LZA", "ligand_name": "Agonist Cmpd 1 (A1LZA)", "mutation": "WT"},
]

ORTHOLOGS: list[tuple[str, str, str]] = [
    ("Human", "Q16740", "Homo sapiens (mitochondrial)"),
    ("Mouse", "O88696", "Mus musculus (mitochondrial)"),
    ("E_coli", "P0A6G7", "Escherichia coli K-12"),
    ("S_aureus", "Q2G036", "Staphylococcus aureus NCTC 8325"),
    ("M_tuberculosis", "P9WPC5", "Mycobacterium tuberculosis ClpP1"),
    ("B_subtilis", "P80244", "Bacillus subtilis 168"),
]

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_3 = {v: k.capitalize() for k, v in AA3_TO_1.items()}


def fetch_cached_bytes(url: str, dest: Path, timeout: int = 60) -> bytes:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_bytes()
    r = SESSION.get(url, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return r.content


def fetch_rcsb_metadata(pdb_ids: list[str]) -> dict[str, dict[str, Any]]:
    cache_p = API_DIR / "rcsb_clpp_16_metadata.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        struct { title }
        rcsb_accession_info { initial_release_date }
        rcsb_entry_info {
          resolution_combined
          experimental_method
        }
        rcsb_primary_citation {
          pdbx_database_id_PubMed
          pdbx_database_id_DOI
          rcsb_journal_abbrev
          year
          title
        }
        assemblies {
          rcsb_id
          pdbx_struct_assembly {
            oligomeric_details
            oligomeric_count
          }
        }
      }
    }
    """
    r = SESSION.post("https://data.rcsb.org/graphql", json={"query": query, "variables": {"ids": pdb_ids}}, timeout=60)
    r.raise_for_status()
    out: dict[str, dict[str, Any]] = {}
    for e in r.json()["data"]["entries"]:
        if not e:
            continue
        info = e.get("rcsb_entry_info") or {}
        cit = e.get("rcsb_primary_citation") or {}
        res_list = info.get("resolution_combined") or []
        out[e["rcsb_id"]] = {
            "title": (e.get("struct") or {}).get("title", ""),
            "release_date": ((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10],
            "resolution_a": round(float(res_list[0]), 2) if res_list else float("nan"),
            "method": info.get("experimental_method", ""),
            "pmid": str(cit.get("pdbx_database_id_PubMed") or ""),
            "doi": str(cit.get("pdbx_database_id_DOI") or ""),
            "journal": str(cit.get("rcsb_journal_abbrev") or ""),
            "year": cit.get("year") or "",
            "assemblies": [
                {
                    "id": a.get("rcsb_id"),
                    "count": (a.get("pdbx_struct_assembly") or {}).get("oligomeric_count"),
                    "details": (a.get("pdbx_struct_assembly") or {}).get("oligomeric_details"),
                }
                for a in (e.get("assemblies") or [])
            ],
        }
    cache_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def tokenize_cif_line(line: str) -> list[str]:
    """Minimal RFC-compliant mmCIF whitespace/quote tokenizer for _atom_site rows."""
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


def parse_mmcif_assembly(cif_gz: Path, seq_offset: int, target_ligand: str) -> dict[str, Any]:
    """Parse protein heavy atoms and target ligand instances from a biological-assembly mmCIF."""
    protein_atoms: list[dict[str, Any]] = []
    ligand_instances: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with gzip.open(cif_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        cols: list[str] = []
        in_atom = False
        idx_map: dict[str, int] = {}
        seen_prot_keys: set[tuple[str, int, str]] = set()
        seen_lig_keys: set[tuple[str, str]] = set()

        for line in fh:
            if line.startswith("_atom_site."):
                cols.append(line.strip().split(".", 1)[1])
                in_atom = True
                continue
            if in_atom and not idx_map:
                idx_map = {c: i for i, c in enumerate(cols)}
            if in_atom and (line.startswith("#") or line.startswith("loop_") or line.startswith("_")):
                if cols:
                    break
            if not in_atom or not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue

            parts = tokenize_cif_line(line)
            if len(parts) < len(cols):
                continue

            # Model 1 only if multi-model
            if "pdbx_PDB_model_num" in idx_map and parts[idx_map["pdbx_PDB_model_num"]] not in ("1", "."):
                continue

            alt = parts[idx_map["label_alt_id"]] if "label_alt_id" in idx_map else "."
            if alt not in (".", "?", "A", "1"):
                continue

            el = parts[idx_map["type_symbol"]].upper().strip() if "type_symbol" in idx_map else "C"
            if el in ("H", "D"):
                continue

            grp = parts[idx_map["group_PDB"]]
            comp = parts[idx_map["auth_comp_id"]].upper().strip()
            ch = parts[idx_map["label_asym_id"]]
            auth_ch = parts[idx_map["auth_asym_id"]]
            atom_name = parts[idx_map["auth_atom_id"]].strip()
            x = float(parts[idx_map["Cartn_x"]])
            y = float(parts[idx_map["Cartn_y"]])
            z = float(parts[idx_map["Cartn_z"]])
            bfac = float(parts[idx_map["B_iso_or_equiv"]]) if "B_iso_or_equiv" in idx_map and parts[idx_map["B_iso_or_equiv"]] not in (".", "?") else 0.0

            if grp == "ATOM" and comp in AA3_TO_1:
                try:
                    resseq = int(parts[idx_map["auth_seq_id"]]) + seq_offset
                except ValueError:
                    continue
                pk = (ch, resseq, atom_name)
                if pk in seen_prot_keys:
                    continue
                seen_prot_keys.add(pk)
                protein_atoms.append({
                    "chain": ch,
                    "auth_chain": auth_ch,
                    "resseq": resseq,
                    "resname": comp,
                    "atom": atom_name,
                    "element": el,
                    "coord": (x, y, z),
                    "bfac": bfac,
                })
            elif target_ligand != "NONE" and comp == target_ligand:
                seq_str = parts[idx_map["auth_seq_id"]]
                inst_id = f"{ch}:{seq_str}"
                lk = (inst_id, atom_name)
                if lk in seen_lig_keys:
                    continue
                seen_lig_keys.add(lk)
                ligand_instances[inst_id].append({
                    "inst_id": inst_id,
                    "chain": ch,
                    "resname": comp,
                    "atom": atom_name,
                    "element": el,
                    "coord": (x, y, z),
                    "bfac": bfac,
                })

    return {
        "protein_atoms": protein_atoms,
        "ligand_instances": dict(ligand_instances),
    }


def fibonacci_sphere_np(n_points: int) -> np.ndarray:
    idx = np.arange(n_points, dtype=np.float64)
    y = 1.0 - (idx / float(n_points - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    golden = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden * idx
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=1)


def compute_voronoi_ligand_bsa(
    lig_atoms: list[dict[str, Any]],
    prot_coords: np.ndarray,
    prot_radii: np.ndarray,
    prot_chains: list[str],
    prot_resseqs: np.ndarray,
    prot_resnames: list[str],
    n_points: int = 160,
    probe_radius: float = PROBE_RADIUS,
) -> dict[str, Any]:
    """Exact Voronoi-additive Shrake-Rupley SASA for a ligand inside the full oligomer.

    Every unbound ligand surface point buried by protein is attributed strictly to
    the single protein atom with minimum signed clearance (dist - (r_prot + probe)),
    guaranteeing exact additive partitioning across subunits and residues:
        sum_chains BSA_chain == sum_residues BSA_res == SASA_free - SASA_complex.
    """
    unit_pts = fibonacci_sphere_np(n_points)
    n_lig = len(lig_atoms)
    lig_coords = np.array([a["coord"] for a in lig_atoms], dtype=np.float64)
    lig_radii = np.array([VDW_RADII.get(a["element"], 1.70) + probe_radius for a in lig_atoms], dtype=np.float64)

    # Pre-filter protein atoms within bounding box of ligand + max possible radius sum
    max_r = float(np.max(lig_radii)) + float(np.max(prot_radii)) + 0.5
    lo = lig_coords.min(axis=0) - max_r
    hi = lig_coords.max(axis=0) + max_r
    mask_box = np.all((prot_coords >= lo) & (prot_coords <= hi), axis=1)
    near_idx = np.nonzero(mask_box)[0]
    p_coords = prot_coords[near_idx]
    p_radii = prot_radii[near_idx]
    p_chains = [prot_chains[k] for k in near_idx]
    p_resseqs = prot_resseqs[near_idx]
    p_resnames = [prot_resnames[k] for k in near_idx]

    sasa_free = 0.0
    sasa_complex = 0.0
    chain_bsa: dict[str, float] = defaultdict(float)
    res_bsa: dict[tuple[str, int, str], float] = defaultdict(float)
    monomer_buried_by_chain: dict[str, float] = defaultdict(float)

    # First pass: determine principal chain later, track full Voronoi attribution & per-chain raw burial
    for i in range(n_lig):
        c0 = lig_coords[i]
        r0 = lig_radii[i]
        patch_area = 4.0 * math.pi * (r0 * r0) / float(n_points)
        pts = c0 + r0 * unit_pts  # (N, 3)

        # Self-occlusion by other ligand heavy atoms -> defines unbound surface points
        unbound = np.ones(n_points, dtype=bool)
        if n_lig > 1:
            d_self = np.linalg.norm(lig_coords - c0, axis=1)
            for j in range(n_lig):
                if j == i or d_self[j] >= r0 + lig_radii[j]:
                    continue
                d2 = np.sum((pts - lig_coords[j]) ** 2, axis=1)
                unbound &= (d2 >= lig_radii[j] * lig_radii[j])

        u_pts = pts[unbound]
        n_u = u_pts.shape[0]
        if n_u == 0:
            continue
        sasa_free += n_u * patch_area

        if p_coords.shape[0] == 0:
            sasa_complex += n_u * patch_area
            continue

        # Filter protein atoms overlapping this specific ligand atom sphere
        d_p = np.linalg.norm(p_coords - c0, axis=1)
        ov = np.nonzero(d_p < (r0 + p_radii))[0]
        if ov.size == 0:
            sasa_complex += n_u * patch_area
            continue

        ov_coords = p_coords[ov]  # (M, 3)
        ov_radii = p_radii[ov]    # (M,)
        # Pairwise distances: (n_u, M)
        diff = u_pts[:, None, :] - ov_coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2))
        clearance = dist - ov_radii[None, :]  # negative means occluded by that protein atom

        min_idx = np.argmin(clearance, axis=1)
        min_clr = clearance[np.arange(n_u), min_idx]
        buried_mask = min_clr < 0.0
        n_exposed = int(np.sum(~buried_mask))
        sasa_complex += n_exposed * patch_area

        # Attribute every buried point strictly to its nearest occluding atom (Voronoi-additive)
        buried_winners = ov[min_idx[buried_mask]]
        for w in buried_winners:
            ch = p_chains[w]
            chain_bsa[ch] += patch_area
            res_bsa[(ch, int(p_resseqs[w]), p_resnames[w])] += patch_area

        # Also track isolated single-chain occlusion per chain (for monomer-only ablation!)
        # A point is occluded by chain C alone if any atom of chain C has clearance < 0
        ov_chains_arr = [p_chains[k] for k in ov]
        unique_ov_chains = set(ov_chains_arr)
        for uc in unique_ov_chains:
            cmask = np.array([c == uc for c in ov_chains_arr], dtype=bool)
            occ_c = np.any(clearance[:, cmask] < 0.0, axis=1)
            monomer_buried_by_chain[uc] += float(np.sum(occ_c)) * patch_area

    bsa_total = sasa_free - sasa_complex
    ranked_chains = sorted(chain_bsa.items(), key=lambda kv: -kv[1])
    sub_a = ranked_chains[0][0] if len(ranked_chains) >= 1 else ""
    bsa_a = ranked_chains[0][1] if len(ranked_chains) >= 1 else 0.0
    sub_b = ranked_chains[1][0] if len(ranked_chains) >= 2 else ""
    bsa_b = ranked_chains[1][1] if len(ranked_chains) >= 2 else 0.0
    bsa_other = sum(v for _, v in ranked_chains[2:])
    bsa_monomer_a_alone = monomer_buried_by_chain.get(sub_a, 0.0) if sub_a else 0.0

    # Residue-level contact list with min heavy-atom distance (< 4.5 A or BSA > 0)
    res_min_dist: dict[tuple[str, int, str], float] = {}
    if p_coords.shape[0] > 0:
        d_mat = np.sqrt(np.sum((lig_coords[:, None, :] - p_coords[None, :, :]) ** 2, axis=2))
        min_d_per_p = np.min(d_mat, axis=0)
        for k in range(p_coords.shape[0]):
            dval = float(min_d_per_p[k])
            if dval <= 4.8:
                rk = (p_chains[k], int(p_resseqs[k]), p_resnames[k])
                if rk not in res_min_dist or dval < res_min_dist[rk]:
                    res_min_dist[rk] = dval

    # Build role-labeled contacts (Subunit_A, Subunit_B, Other)
    contacts: list[dict[str, Any]] = []
    all_rkeys = set(res_bsa.keys()) | {rk for rk, dv in res_min_dist.items() if dv <= 4.5}
    for rk in sorted(all_rkeys, key=lambda x: (-res_bsa.get(x, 0.0), res_min_dist.get(x, 99.0))):
        ch, rseq, rname = rk
        role = "Subunit_A" if ch == sub_a else ("Subunit_B" if ch == sub_b else "Other")
        contacts.append({
            "subunit_role": role,
            "chain": ch,
            "resseq": rseq,
            "resname": rname,
            "bsa_a2": round(res_bsa.get(rk, 0.0), 3),
            "min_dist_a": round(res_min_dist.get(rk, 9.99), 3),
        })

    return {
        "sasa_free_a2": sasa_free,
        "sasa_complex_a2": sasa_complex,
        "bsa_total_a2": bsa_total,
        "pct_buried": (100.0 * bsa_total / sasa_free) if sasa_free > 0 else 0.0,
        "subunit_a_chain": sub_a,
        "subunit_b_chain": sub_b,
        "bsa_subunit_a_a2": bsa_a,
        "bsa_subunit_b_a2": bsa_b,
        "bsa_other_a2": bsa_other,
        "pct_bsa_subunit_b": (100.0 * bsa_b / bsa_total) if bsa_total > 0 else 0.0,
        "bsa_monomer_a_alone_a2": bsa_monomer_a_alone,
        "oligomer_bsa_gain_a2": bsa_total - bsa_monomer_a_alone,
        "voronoi_closure_err_a2": abs((bsa_a + bsa_b + bsa_other) - bsa_total),
        "n_heavy_atoms": n_lig,
        "mean_bfac": float(np.mean([a["bfac"] for a in lig_atoms])),
        "contacts": contacts,
    }


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (rmsd, R, P_mean, Q_mean) aligning P onto Q."""
    p_c = P.mean(axis=0)
    q_c = Q.mean(axis=0)
    P0 = P - p_c
    Q0 = Q - q_c
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    P_aligned = P0 @ R.T
    diff = P_aligned - Q0
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rmsd, R, p_c, q_c


def partition_rings(chain_centroids: dict[str, np.ndarray]) -> tuple[list[list[str]], np.ndarray, float | None]:
    """Partition 7 chains into 1 ring or 14 chains into 2 heptameric rings via PCA symmetry axis."""
    chains = sorted(chain_centroids.keys())
    pts = np.array([chain_centroids[c] for c in chains], dtype=np.float64)
    center = pts.mean(axis=0)
    X = pts - center

    if len(chains) <= 7:
        # Normal to the 7-mer ring plane is the smallest singular vector!
        _, _, Vt = np.linalg.svd(X)
        axis = Vt[-1]
        axis = axis / np.linalg.norm(axis)
        return [chains], axis, None

    # For 14-mer: split along principal inter-ring separation vector (or check 3 PCA axes for clean 7+7 split)
    _, _, Vt = np.linalg.svd(X)
    best_axis = None
    best_sep = -1.0
    best_rings: list[list[str]] = []
    for k in range(3):
        ax = Vt[k]
        proj = X @ ax
        order = np.argsort(proj)
        # Check gap between 7th and 8th chain
        sep = float(proj[order[7]] - proj[order[6]])
        g1 = [chains[i] for i in order[:7]]
        g2 = [chains[i] for i in order[7:]]
        c1 = np.mean([chain_centroids[c] for c in g1], axis=0)
        c2 = np.mean([chain_centroids[c] for c in g2], axis=0)
        if sep > best_sep:
            best_sep = sep
            best_axis = (c2 - c1) / np.linalg.norm(c2 - c1)
            best_rings = [g1, g2]

    c1 = np.mean([chain_centroids[c] for c in best_rings[0]], axis=0)
    c2 = np.mean([chain_centroids[c] for c in best_rings[1]], axis=0)
    ring_height = float(np.linalg.norm(c2 - c1))
    assert best_axis is not None
    return best_rings, best_axis, ring_height


def ring_radial_diameter(
    ca_by_chain: dict[str, dict[int, np.ndarray]],
    ring_chains: list[str],
    axis: np.ndarray,
    resseq_candidates: list[int],
) -> tuple[float | None, int | None]:
    """Compute axial pore diameter (2 * mean radial distance from 7-fold ring axis) for given residues."""
    # Compute ring centroid from universal core CAs of chains in this ring
    ring_pts = []
    for ch in ring_chains:
        for r in range(75, 180):
            if r in ca_by_chain[ch]:
                ring_pts.append(ca_by_chain[ch][r])
    if not ring_pts:
        return None, None
    origin = np.mean(ring_pts, axis=0)

    best_d = None
    best_res = None
    for r in resseq_candidates:
        pts = [ca_by_chain[ch][r] for ch in ring_chains if r in ca_by_chain[ch]]
        if len(pts) < 5:
            continue
        arr = np.array(pts, dtype=np.float64) - origin
        axial = (arr @ axis)[:, None] * axis[None, :]
        radial = np.linalg.norm(arr - axial, axis=1)
        diam = 2.0 * float(np.mean(radial))
        if best_d is None or diam < best_d:
            best_d = diam
            best_res = r
    return best_d, best_res


def fetch_ortholog_sequence(acc: str) -> tuple[str, str]:
    """Fetch Swiss-Prot protein sequence live from EBI Proteins API (with UniProt/NCBI fallbacks)."""
    cache_p = API_DIR / f"seq_{acc}.json"
    if cache_p.exists():
        d = json.loads(cache_p.read_text(encoding="utf-8"))
        return d["sequence"], d["source"]

    # 1. EBI Proteins REST API (official UniProtKB mirror, fast IPv4)
    try:
        r = SESSION.get(f"https://www.ebi.ac.uk/proteins/api/proteins/{acc}", headers={"Accept": "application/json"}, timeout=15)
        if r.status_code == 200:
            d = r.json()
            seq = (d.get("sequence") or {}).get("sequence", "")
            if seq:
                cache_p.write_text(json.dumps({"accession": acc, "sequence": seq, "source": "EBI_Proteins_UniProtKB"}, indent=2), encoding="utf-8")
                return seq, "EBI_Proteins_UniProtKB"
    except Exception:
        pass

    # 2. NCBI E-utilities Swiss-Prot fallback
    time.sleep(0.35)
    sr = SESSION.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "protein", "term": f"{acc}[Accession]", "retmode": "json"},
        timeout=20,
    ).json()
    ids = sr.get("esearchresult", {}).get("idlist", [])
    if not ids:
        raise RuntimeError(f"Could not fetch ortholog sequence for {acc}")
    time.sleep(0.35)
    fa = SESSION.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        params={"db": "protein", "id": ids[0], "rettype": "fasta", "retmode": "text"},
        timeout=20,
    ).text
    seq = "".join(line.strip() for line in fa.splitlines() if line.strip() and not line.startswith(">"))
    cache_p.write_text(json.dumps({"accession": acc, "sequence": seq, "source": "NCBI_SwissProt"}, indent=2), encoding="utf-8")
    return seq, "NCBI_SwissProt"


# Compact BLOSUM62 similarity scoring for accurate global Needleman-Wunsch alignment
BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
BLOSUM62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
B62 = {(a, b): BLOSUM62_ROWS[i][j] for i, a in enumerate(BLOSUM62_ORDER) for j, b in enumerate(BLOSUM62_ORDER)}


def nw_align(seq1: str, seq2: str, gap_open: int = -10, gap_ext: int = -1) -> tuple[str, str]:
    """Affine-gap Needleman-Wunsch global alignment with BLOSUM62."""
    n, m = len(seq1), len(seq2)
    NEG = -10**9
    M = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    Ix = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    Iy = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    trM = np.zeros((n + 1, m + 1), dtype=np.int8)
    trX = np.zeros((n + 1, m + 1), dtype=np.int8)
    trY = np.zeros((n + 1, m + 1), dtype=np.int8)

    M[0, 0] = 0
    for i in range(1, n + 1):
        Ix[i, 0] = gap_open + (i - 1) * gap_ext
        trX[i, 0] = 1
    for j in range(1, m + 1):
        Iy[0, j] = gap_open + (j - 1) * gap_ext
        trY[0, j] = 2

    for i in range(1, n + 1):
        a = seq1[i - 1]
        for j in range(1, m + 1):
            b = seq2[j - 1]
            sc = B62.get((a, b), -1)
            # M[i, j]
            cands = (M[i - 1, j - 1], Ix[i - 1, j - 1], Iy[i - 1, j - 1])
            best_k = 0 if cands[0] >= cands[1] and cands[0] >= cands[2] else (1 if cands[1] >= cands[2] else 2)
            M[i, j] = cands[best_k] + sc
            trM[i, j] = best_k
            # Ix[i, j] (gap in seq2)
            o_x = M[i - 1, j] + gap_open
            e_x = Ix[i - 1, j] + gap_ext
            if o_x >= e_x:
                Ix[i, j] = o_x
                trX[i, j] = 0
            else:
                Ix[i, j] = e_x
                trX[i, j] = 1
            # Iy[i, j] (gap in seq1)
            o_y = M[i, j - 1] + gap_open
            e_y = Iy[i, j - 1] + gap_ext
            if o_y >= e_y:
                Iy[i, j] = o_y
                trY[i, j] = 0
            else:
                Iy[i, j] = e_y
                trY[i, j] = 2

    end_vals = (M[n, m], Ix[n, m], Iy[n, m])
    state = 0 if end_vals[0] >= end_vals[1] and end_vals[0] >= end_vals[2] else (1 if end_vals[1] >= end_vals[2] else 2)
    a1, a2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if state == 0:
            prev = int(trM[i, j])
            a1.append(seq1[i - 1])
            a2.append(seq2[j - 1])
            i -= 1
            j -= 1
            state = prev
        elif state == 1:
            prev = int(trX[i, j])
            a1.append(seq1[i - 1])
            a2.append("-")
            i -= 1
            state = prev
        else:
            prev = int(trY[i, j])
            a1.append("-")
            a2.append(seq2[j - 1])
            j -= 1
            state = prev
    return "".join(reversed(a1)), "".join(reversed(a2))


def fetch_clinvar_clpp() -> list[dict[str, Any]]:
    cache_p = API_DIR / "clinvar_clpp_raw.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    time.sleep(0.35)
    r = SESSION.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "clinvar", "term": "CLPP[gene] AND single_gene[prop]", "retmax": 1000, "retmode": "json"},
        timeout=30,
    )
    r.raise_for_status()
    ids = r.json()["esearchresult"]["idlist"]
    records: list[dict[str, Any]] = []
    for start in range(0, len(ids), 180):
        batch = ids[start:start + 180]
        time.sleep(0.4)
        sr = SESSION.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            params={"db": "clinvar", "id": ",".join(batch), "retmode": "json"},
            timeout=30,
        )
        sr.raise_for_status()
        res = sr.json().get("result", {})
        for uid in batch:
            rec = res.get(uid)
            if isinstance(rec, dict):
                records.append(rec)
    cache_p.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def classify_clinvar_germline(desc: str) -> str:
    d = desc.lower().strip()
    if "conflicting" in d:
        return "Conflicting"
    if "pathogenic" in d and "benign" not in d:
        return "Pathogenic_LP"
    if "benign" in d and "pathogenic" not in d:
        return "Benign_LB"
    if "uncertain" in d:
        return "VUS"
    return "Other"


def main() -> None:
    print("=== Step 1: Fetching RCSB GraphQL metadata & 16 biological assemblies ===")
    pdb_ids = [s["pdb_id"] for s in STRUCTURES]
    rcsb_meta = fetch_rcsb_metadata(pdb_ids)

    parsed: dict[str, dict[str, Any]] = {}
    ca_maps: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    all_common_sets: list[set[int]] = []

    for s in STRUCTURES:
        pid, asm, off, lig = s["pdb_id"], s["asm"], s["offset"], s["ligand_ccd"]
        cif_gz = PDB_DIR / f"{pid}-assembly{asm}.cif.gz"
        fetch_cached_bytes(f"https://files.rcsb.org/download/{pid}-assembly{asm}.cif.gz", cif_gz)
        pdata = parse_mmcif_assembly(cif_gz, off, lig)
        parsed[pid] = pdata

        c_ca: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
        for a in pdata["protein_atoms"]:
            if a["atom"] == "CA":
                c_ca[a["chain"]][a["resseq"]] = np.array(a["coord"], dtype=np.float64)
        ca_maps[pid] = dict(c_ca)
        all_common_sets.append(set.intersection(*(set(v.keys()) for v in c_ca.values())))

    universal_core_res = sorted(set.intersection(*all_common_sets))
    print(f"Universal core C-alpha residues across ALL chains of ALL 16 assemblies: n={len(universal_core_res)} ({universal_core_res[0]}..{universal_core_res[-1]})")

    # Reference monomer coordinates from 1TG6 chain A
    ref_ch = sorted(ca_maps["1TG6"].keys())[0]
    ref_core_xyz = np.array([ca_maps["1TG6"][ref_ch][r] for r in universal_core_res], dtype=np.float64)

    # Check which axial collar residues near the N-terminal lumen are universal
    collar_candidates = [r for r in universal_core_res if 75 <= r <= 82]

    print("=== Step 2: Computing Voronoi-additive 160-pt (+ 960-pt) SASA & Oligomeric Gating ===")
    summary_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    pocket_res_sets: dict[str, set[tuple[str, int]]] = {}
    convergence_checks: list[dict[str, Any]] = []
    monomer_ablation_list: list[dict[str, Any]] = []
    per_struct_details: dict[str, Any] = {}

    for s in STRUCTURES:
        pid = s["pdb_id"]
        meta = rcsb_meta[pid]
        pdata = parsed[pid]
        prot_atoms = pdata["protein_atoms"]
        lig_insts = pdata["ligand_instances"]
        c_ca = ca_maps[pid]
        chains = sorted(c_ca.keys())
        n_chains = len(chains)

        # Build atom lookup per chain & residue
        atom_lookup: dict[tuple[str, int, str], np.ndarray] = {}
        chain_res_sets: dict[str, set[int]] = defaultdict(set)
        for a in prot_atoms:
            atom_lookup[(a["chain"], a["resseq"], a["atom"])] = np.array(a["coord"], dtype=np.float64)
            chain_res_sets[a["chain"]].add(a["resseq"])

        # Partition into 1 heptamer ring or 2 heptamer rings (tetradecamer)
        chain_centroids = {
            ch: np.mean([c_ca[ch][r] for r in universal_core_res], axis=0)
            for ch in chains
        }
        rings, sym_axis, ring_height = partition_rings(chain_centroids)
        olig_state = "Tetradecamer" if n_chains == 14 else "Heptamer"

        # Monomer core C-alpha RMSD vs 1TG6 across all chains
        chain_rmsds = []
        for ch in chains:
            xyz = np.array([c_ca[ch][r] for r in universal_core_res], dtype=np.float64)
            rmsd, _, _, _ = kabsch_rmsd(xyz, ref_core_xyz)
            chain_rmsds.append(rmsd)
        core_rmsd_mean = float(np.mean(chain_rmsds))

        # Catalytic triad geometry across all chains
        s153_h178_og = []
        h178_d227_hb = []
        ca_153_178 = []
        ca_178_227 = []
        c144_to_s153_ca = []
        for ch in chains:
            if (ch, 153, "OG") in atom_lookup and (ch, 178, "NE2") in atom_lookup:
                s153_h178_og.append(float(np.linalg.norm(atom_lookup[(ch, 153, "OG")] - atom_lookup[(ch, 178, "NE2")])))
            if (ch, 178, "ND1") in atom_lookup:
                d_ods = [atom_lookup[(ch, 227, od)] for od in ("OD1", "OD2") if (ch, 227, od) in atom_lookup]
                if d_ods:
                    h178_d227_hb.append(min(float(np.linalg.norm(atom_lookup[(ch, 178, "ND1")] - od)) for od in d_ods))
            if 153 in c_ca[ch] and 178 in c_ca[ch]:
                ca_153_178.append(float(np.linalg.norm(c_ca[ch][153] - c_ca[ch][178])))
            if 178 in c_ca[ch] and 227 in c_ca[ch]:
                ca_178_227.append(float(np.linalg.norm(c_ca[ch][178] - c_ca[ch][227])))
            if 144 in c_ca[ch] and 153 in c_ca[ch]:
                c144_to_s153_ca.append(float(np.linalg.norm(c_ca[ch][144] - c_ca[ch][153])))

        og_ne2 = float(np.mean(s153_h178_og)) if s153_h178_og else float("nan")
        nd1_od = float(np.mean(h178_d227_hb)) if h178_d227_hb else float("nan")
        ca153_178_m = float(np.mean(ca_153_178)) if ca_153_178 else float("nan")
        ca178_227_m = float(np.mean(ca_178_227)) if ca_178_227 else float("nan")
        ca178_227_min = float(np.min(ca_178_227)) if ca_178_227 else float("nan")
        ca178_227_max = float(np.max(ca_178_227)) if ca_178_227 else float("nan")

        if s["mutation"] == "S153A":
            triad_status = "S153A_Aligned" if (not math.isnan(nd1_od) and nd1_od <= 3.3 and ca153_178_m <= 8.5) else "S153A_Distorted"
        elif not math.isnan(og_ne2) and not math.isnan(nd1_od) and og_ne2 <= 3.6 and nd1_od <= 3.3:
            triad_status = "Aligned"
        else:
            triad_status = "Distorted"

        # Axial pore collar diameter (universal residue Ile75) + innermost 75-82 & N-terminal gate (57-74) ordering
        collar_diams = []
        innermost_75_82_res = None
        gate_min_diams = []
        gate_min_res_used = None
        for r_chains in rings:
            cd, cr = ring_radial_diameter(c_ca, r_chains, sym_axis, collar_candidates)
            if cd is not None:
                collar_diams.append(cd)
                innermost_75_82_res = cr
            gd, gr = ring_radial_diameter(c_ca, r_chains, sym_axis, list(range(57, 75)))
            if gd is not None:
                gate_min_diams.append(gd)
                gate_min_res_used = gr

        # Measure axial entrance collar diameter universally at UniProt Q16740 residue Ile75
        res75_diams = []
        for r_chains in rings:
            d75, _ = ring_radial_diameter(c_ca, r_chains, sym_axis, [75])
            if d75 is not None:
                res75_diams.append(d75)
        axial_collar_diam_a = float(np.mean(res75_diams)) if res75_diams else float("nan")
        collar_res_used = 75 if res75_diams else innermost_75_82_res
        gate_apex_diam_a = float(np.mean(gate_min_diams)) if gate_min_diams else float("nan")

        # N-terminal gate (57-74) and handle-region (180-204) completeness averaged across chains
        gate_counts = [len(chain_res_sets[ch] & set(range(57, 75))) for ch in chains]
        handle_counts = [len(chain_res_sets[ch] & set(range(180, 205))) for ch in chains]
        n_term_first_min = min(min(chain_res_sets[ch]) for ch in chains)
        gate_resolved_mean = float(np.mean(gate_counts))
        handle_resolved_mean = float(np.mean(handle_counts))

        # Voronoi-additive SASA if ligand present
        prot_coords = np.array([a["coord"] for a in prot_atoms], dtype=np.float64)
        prot_radii = np.array([VDW_RADII.get(a["element"], 1.70) + PROBE_RADIUS for a in prot_atoms], dtype=np.float64)
        prot_chains = [a["chain"] for a in prot_atoms]
        prot_resseqs = np.array([a["resseq"] for a in prot_atoms], dtype=np.int32)
        prot_resnames = [a["resname"] for a in prot_atoms]

        bsa_total = 0.0
        bsa_sd = 0.0
        pct_buried = 0.0
        bsa_a = 0.0
        bsa_b = 0.0
        bsa_other = 0.0
        pct_b = 0.0
        bsa_mono_a = 0.0
        n_lig_copies = len(lig_insts)
        rep_inst_id = ""
        conv_960_diff_pct = 0.0
        rep_contacts: list[dict[str, Any]] = []

        if lig_insts:
            inst_results = []
            # Filter out incomplete partial fragments if full copies exist
            max_atoms = max(len(v) for v in lig_insts.values())
            valid_insts = {k: v for k, v in lig_insts.items() if len(v) >= max_atoms - 1}
            n_lig_copies = len(valid_insts)
            for iid in sorted(valid_insts.keys()):
                res160 = compute_voronoi_ligand_bsa(
                    valid_insts[iid], prot_coords, prot_radii, prot_chains, prot_resseqs, prot_resnames, n_points=160
                )
                res160["inst_id"] = iid
                inst_results.append(res160)

            bsa_vals = [r["bsa_total_a2"] for r in inst_results]
            bsa_total = float(np.mean(bsa_vals))
            bsa_sd = float(np.std(bsa_vals, ddof=1)) if len(bsa_vals) > 1 else 0.0
            pct_buried = float(np.mean([r["pct_buried"] for r in inst_results]))
            bsa_a = float(np.mean([r["bsa_subunit_a_a2"] for r in inst_results]))
            bsa_b = float(np.mean([r["bsa_subunit_b_a2"] for r in inst_results]))
            bsa_other = float(np.mean([r["bsa_other_a2"] for r in inst_results]))
            pct_b = float(np.mean([r["pct_bsa_subunit_b"] for r in inst_results]))
            bsa_mono_a = float(np.mean([r["bsa_monomer_a_alone_a2"] for r in inst_results]))

            # Select canonical representative instance closest to mean BSA
            rep = min(inst_results, key=lambda r: abs(r["bsa_total_a2"] - bsa_total))
            rep_inst_id = rep["inst_id"]
            rep_contacts = rep["contacts"]

            # 960-point convergence check on representative ligand copy
            res960 = compute_voronoi_ligand_bsa(
                valid_insts[rep_inst_id], prot_coords, prot_radii, prot_chains, prot_resseqs, prot_resnames, n_points=960
            )
            diff_a2 = abs(rep["bsa_total_a2"] - res960["bsa_total_a2"])
            conv_960_diff_pct = (100.0 * diff_a2 / res960["bsa_total_a2"]) if res960["bsa_total_a2"] > 0 else 0.0
            convergence_checks.append({
                "pdb_id": pid,
                "ligand_ccd": s["ligand_ccd"],
                "rep_inst": rep_inst_id,
                "bsa_160_a2": round(rep["bsa_total_a2"], 2),
                "bsa_960_a2": round(res960["bsa_total_a2"], 2),
                "abs_diff_a2": round(diff_a2, 2),
                "rel_diff_pct": round(conv_960_diff_pct, 3),
                "voronoi_closure_err_a2": round(rep["voronoi_closure_err_a2"], 6),
            })

            monomer_ablation_list.append({
                "pdb_id": pid,
                "ligand_ccd": s["ligand_ccd"],
                "mod_class": s["mod_class"],
                "bsa_oligomer_a2": round(bsa_total, 2),
                "bsa_monomer_a_only_a2": round(bsa_mono_a, 2),
                "missed_inter_subunit_bsa_a2": round(bsa_total - bsa_mono_a, 2),
                "pct_missed_by_monomer": round(100.0 * (bsa_total - bsa_mono_a) / bsa_total, 2) if bsa_total > 0 else 0.0,
                "bsa_other_chains_a2": round(bsa_other, 3),
            })

            # Save contact rows (only residues with BSA >= 1.0 A^2 or heavy-atom dist <= 4.2 A)
            pset: set[tuple[str, int]] = set()
            for c in rep_contacts:
                if c["bsa_a2"] >= 1.0 or c["min_dist_a"] <= 4.2:
                    contact_rows.append({
                        "pdb_id": pid,
                        "ligand_ccd": s["ligand_ccd"],
                        "mod_class": s["mod_class"],
                        "rep_instance": rep_inst_id,
                        "subunit_role": c["subunit_role"],
                        "chain": c["chain"],
                        "resseq": c["resseq"],
                        "resname": c["resname"],
                        "bsa_a2": round(c["bsa_a2"], 2),
                        "min_dist_a": round(c["min_dist_a"], 2),
                    })
                    if c["bsa_a2"] >= 2.0:
                        pset.add((c["subunit_role"], c["resseq"]))
            pocket_res_sets[pid] = pset

        row = {
            "pdb_id": pid,
            "group": s["group"],
            "mod_class": s["mod_class"],
            "mutation": s["mutation"],
            "ligand_ccd": s["ligand_ccd"],
            "ligand_name": s["ligand_name"],
            "method": meta["method"],
            "resolution_a": meta["resolution_a"],
            "pmid": meta["pmid"],
            "oligomeric_state": olig_state,
            "n_chains": n_chains,
            "n_lig_copies": n_lig_copies,
            "core_rmsd_vs_1tg6_a": round(core_rmsd_mean, 2),
            "ser153_his178_a": "" if math.isnan(og_ne2) else round(og_ne2, 2),
            "his178_asp227_a": "" if math.isnan(nd1_od) else round(nd1_od, 2),
            "triad_ca153_178_a": round(ca153_178_m, 2),
            "triad_status": triad_status,
            "axial_collar75_diam_a": round(axial_collar_diam_a, 2),
            "gate_apex_diam_a": "" if math.isnan(gate_apex_diam_a) else round(gate_apex_diam_a, 2),
            "gate_57_74_resolved": round(gate_resolved_mean, 1),
            "handle_180_204_resolved": round(handle_resolved_mean, 1),
            "ring_height_a": "" if ring_height is None else round(ring_height, 2),
            "bsa_total_a2": round(bsa_total, 2),
            "bsa_sd_a2": round(bsa_sd, 2),
            "pct_buried": round(pct_buried, 1),
            "bsa_subunit_a_a2": round(bsa_a, 2),
            "bsa_subunit_b_a2": round(bsa_b, 2),
            "bsa_other_a2": round(bsa_other, 2),
            "pct_bsa_subunit_b": round(pct_b, 1),
            "jaccard_vs_6dl7": 0.0,
        }
        summary_rows.append(row)
        per_struct_details[pid] = {
            "n_term_first_min": n_term_first_min,
            "gate_min_res_used": gate_min_res_used,
            "collar_res_used": collar_res_used,
            "collar_res_label": "Ile75" if collar_res_used == 75 else str(collar_res_used),
            "innermost_75_82_res": innermost_75_82_res,
            "c144_to_s153_ca_a": round(float(np.mean(c144_to_s153_ca)), 2) if c144_to_s153_ca else None,
            "triad_ca178_227_a": round(ca178_227_m, 2),
            "triad_ca178_227_min_a": round(ca178_227_min, 2),
            "triad_ca178_227_max_a": round(ca178_227_max, 2),
        }
        print(
            f"  {pid} ({olig_state:12s}, {n_chains:2d}ch, {s['ligand_ccd']:5s}x{n_lig_copies:2d}): "
            f"RMSD={core_rmsd_mean:.2f}A | Triad S-H={row['ser153_his178_a'] or 'S153A'} H-D={row['his178_asp227_a']} ({triad_status}) | "
            f"Collar75={axial_collar_diam_a:.2f}A | Handle={handle_resolved_mean:.1f}/25 | "
            f"BSA={bsa_total:.1f}A2 (A={bsa_a:.1f}, B={bsa_b:.1f}, {pct_b:.1f}% B)"
        )

    # Compute Jaccard overlap vs 6DL7 (ONC201/dordaviprone) H-pocket contact set
    ref_onc_set = pocket_res_sets["6DL7"]
    for row in summary_rows:
        pid = row["pdb_id"]
        if pid in pocket_res_sets and pocket_res_sets[pid]:
            ps = pocket_res_sets[pid]
            inter = len(ps & ref_onc_set)
            union = len(ps | ref_onc_set)
            row["jaccard_vs_6dl7"] = round(inter / union, 3) if union > 0 else 0.0
        else:
            row["jaccard_vs_6dl7"] = 0.0

    # Write clpp_sasa_summary.csv & clpp_pocket_contacts.csv
    with open(ROOT / "clpp_sasa_summary.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with open(ROOT / "clpp_pocket_contacts.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(contact_rows[0].keys()))
        w.writeheader()
        w.writerows(contact_rows)

    # Identify consensus H-pocket residues (contacting >= 5 of the 10 H-pocket complexes with BSA >= 2.0 A^2)
    hpocket_pdbs = [s["pdb_id"] for s in STRUCTURES if s["mod_class"].startswith("HPocket_")]
    hpocket_res_freq = Counter()
    hpocket_res_role = defaultdict(Counter)
    hpocket_res_bsa = defaultdict(list)
    for cr in contact_rows:
        if cr["pdb_id"] in hpocket_pdbs and cr["bsa_a2"] >= 2.0:
            hpocket_res_freq[cr["resseq"]] += 1
            hpocket_res_role[cr["resseq"]][cr["subunit_role"]] += 1
            hpocket_res_bsa[cr["resseq"]].append(cr["bsa_a2"])

    consensus_hpocket_res = sorted([r for r, cnt in hpocket_res_freq.items() if cnt >= 5])
    print(f"\nConsensus H-pocket residues (>=5/{len(hpocket_pdbs)} complexes, BSA>=2 A^2): n={len(consensus_hpocket_res)} -> {consensus_hpocket_res}")

    # Specific C144R rescue & Heptamer vs Tetradecamer forensics
    row_map = {r["pdb_id"]: r for r in summary_rows}

    # Distance from residue 144 to nearest ligand atom in 7UVR vs 9PNC
    def min_res_to_lig_dist(pid: str, target_res: int) -> float:
        pa = [np.array(a["coord"]) for a in parsed[pid]["protein_atoms"] if a["resseq"] == target_res]
        la = [np.array(a["coord"]) for inst in parsed[pid]["ligand_instances"].values() for a in inst]
        if not pa or not la:
            return float("nan")
        P = np.array(pa)
        L = np.array(la)
        return float(np.min(np.sqrt(np.sum((P[:, None, :] - L[None, :, :]) ** 2, axis=2))))

    c144r_rescue_audit = {
        "9PN7_C144R_apo": {
            "resolution_a": row_map["9PN7"]["resolution_a"],
            "oligomeric_state": row_map["9PN7"]["oligomeric_state"],
            "core_rmsd_vs_1tg6_a": row_map["9PN7"]["core_rmsd_vs_1tg6_a"],
            "ser153_his178_a": row_map["9PN7"]["ser153_his178_a"],
            "his178_asp227_a": row_map["9PN7"]["his178_asp227_a"],
            "triad_status": row_map["9PN7"]["triad_status"],
            "axial_collar75_diam_a": row_map["9PN7"]["axial_collar75_diam_a"],
            "ring_height_a": row_map["9PN7"]["ring_height_a"],
            "gate_57_74_resolved": row_map["9PN7"]["gate_57_74_resolved"],
            "handle_180_204_resolved": row_map["9PN7"]["handle_180_204_resolved"],
        },
        "9PNC_C144R_TR65": {
            "resolution_a": row_map["9PNC"]["resolution_a"],
            "oligomeric_state": row_map["9PNC"]["oligomeric_state"],
            "core_rmsd_vs_1tg6_a": row_map["9PNC"]["core_rmsd_vs_1tg6_a"],
            "ser153_his178_a": row_map["9PNC"]["ser153_his178_a"],
            "his178_asp227_a": row_map["9PNC"]["his178_asp227_a"],
            "triad_status": row_map["9PNC"]["triad_status"],
            "axial_collar75_diam_a": row_map["9PNC"]["axial_collar75_diam_a"],
            "ring_height_a": row_map["9PNC"]["ring_height_a"],
            "gate_57_74_resolved": row_map["9PNC"]["gate_57_74_resolved"],
            "handle_180_204_resolved": row_map["9PNC"]["handle_180_204_resolved"],
            "bsa_total_a2": row_map["9PNC"]["bsa_total_a2"],
            "pct_bsa_subunit_b": row_map["9PNC"]["pct_bsa_subunit_b"],
            "jaccard_vs_6dl7": row_map["9PNC"]["jaccard_vs_6dl7"],
            "arg144_to_tr65_min_dist_a": round(min_res_to_lig_dist("9PNC", 144), 2),
        },
        "7UVR_WT_TR65": {
            "resolution_a": row_map["7UVR"]["resolution_a"],
            "core_rmsd_vs_1tg6_a": row_map["7UVR"]["core_rmsd_vs_1tg6_a"],
            "ser153_his178_a": row_map["7UVR"]["ser153_his178_a"],
            "his178_asp227_a": row_map["7UVR"]["his178_asp227_a"],
            "triad_status": row_map["7UVR"]["triad_status"],
            "axial_collar75_diam_a": row_map["7UVR"]["axial_collar75_diam_a"],
            "ring_height_a": row_map["7UVR"]["ring_height_a"],
            "bsa_total_a2": row_map["7UVR"]["bsa_total_a2"],
            "pct_bsa_subunit_b": row_map["7UVR"]["pct_bsa_subunit_b"],
            "cys144_to_tr65_min_dist_a": round(min_res_to_lig_dist("7UVR", 144), 2),
        },
        "deltas_9PNC_minus_9PN7": {
            "delta_ser153_his178_a": round(float(row_map["9PNC"]["ser153_his178_a"]) - float(row_map["9PN7"]["ser153_his178_a"]), 2),
            "delta_his178_asp227_a": round(float(row_map["9PNC"]["his178_asp227_a"]) - float(row_map["9PN7"]["his178_asp227_a"]), 2),
            "delta_axial_collar75_a": round(float(row_map["9PNC"]["axial_collar75_diam_a"]) - float(row_map["9PN7"]["axial_collar75_diam_a"]), 2),
            "delta_ring_height_a": round(float(row_map["9PNC"]["ring_height_a"]) - float(row_map["9PN7"]["ring_height_a"]), 2),
            "delta_gate_57_74_resolved": round(float(row_map["9PNC"]["gate_57_74_resolved"]) - float(row_map["9PN7"]["gate_57_74_resolved"]), 1),
            "delta_handle_180_204_resolved": round(float(row_map["9PNC"]["handle_180_204_resolved"]) - float(row_map["9PN7"]["handle_180_204_resolved"]), 1),
            "delta_core_rmsd_a": round(float(row_map["9PNC"]["core_rmsd_vs_1tg6_a"]) - float(row_map["9PN7"]["core_rmsd_vs_1tg6_a"]), 2),
            "delta_tr65_bsa_9PNC_minus_7UVR_a2": round(float(row_map["9PNC"]["bsa_total_a2"]) - float(row_map["7UVR"]["bsa_total_a2"]), 2),
        },
    }

    # Heptamer vs Tetradecamer comparison
    hept_rows = [r for r in summary_rows if r["oligomeric_state"] == "Heptamer" and r["pdb_id"] != "6DL7"]
    act_rows = [r for r in summary_rows if r["mod_class"] in ("HPocket_Activator", "HPocket_Activator_Rescue")]
    hept_vs_tetra_audit = {
        "true_heptamers": [r["pdb_id"] for r in hept_rows],
        "heptamer_mean_collar75_a": round(float(np.mean([r["axial_collar75_diam_a"] for r in hept_rows])), 2),
        "heptamer_mean_core_rmsd_a": round(float(np.mean([r["core_rmsd_vs_1tg6_a"] for r in hept_rows])), 2),
        "heptamer_mean_handle_resolved": round(float(np.mean([r["handle_180_204_resolved"] for r in hept_rows])), 1),
        "activator_hpocket_pdbs": [r["pdb_id"] for r in act_rows],
        "activator_mean_bsa_a2": round(float(np.mean([r["bsa_total_a2"] for r in act_rows])), 2),
        "activator_mean_pct_buried": round(float(np.mean([r["pct_buried"] for r in act_rows])), 1),
        "activator_mean_pct_sub_b": round(float(np.mean([r["pct_bsa_subunit_b"] for r in act_rows])), 1),
        "activator_mean_collar75_a": round(float(np.mean([r["axial_collar75_diam_a"] for r in act_rows])), 2),
        "activator_mean_core_rmsd_a": round(float(np.mean([r["core_rmsd_vs_1tg6_a"] for r in act_rows])), 2),
        "9XYH_inhibitor_bsa_a2": row_map["9XYH"]["bsa_total_a2"],
        "9XYH_inhibitor_pct_buried": row_map["9XYH"]["pct_buried"],
        "9XYH_inhibitor_pct_sub_b": row_map["9XYH"]["pct_bsa_subunit_b"],
        "9XYH_inhibitor_jaccard_vs_6dl7": row_map["9XYH"]["jaccard_vs_6dl7"],
        "9XYH_inhibitor_stoichiometry": f"{row_map['9XYH']['n_lig_copies']}/{row_map['9XYH']['n_chains']}",
        "9XYH_unique_contacts": sorted(
            f"{c['subunit_role'][0]}{c['subunit_role'][-1]}:{AA1_TO_3.get(AA3_TO_1.get(c['resname'], 'X'), c['resname'])}{c['resseq']}"
            for c in contact_rows
            if c["pdb_id"] == "9XYH" and c["bsa_a2"] >= 5.0 and (c["subunit_role"], c["resseq"]) not in ref_onc_set
        ),
    }

    print("=== Step 3: Motif-Anchored 6-Species ClpP Ortholog Conservation ===")
    seqs: dict[str, str] = {}
    seq_sources: dict[str, str] = {}
    for sp_key, acc, _ in ORTHOLOGS:
        sq, src = fetch_ortholog_sequence(acc)
        seqs[sp_key] = sq
        seq_sources[sp_key] = src

    human_seq = seqs["Human"]
    assert human_seq[74] == "I", f"Q16740 residue 75 expected Ile (I), got {human_seq[74]}"
    assert human_seq[152] == "S" and human_seq[177] == "H" and human_seq[226] == "D", "Q16740 triad mismatch!"
    human_mature = human_seq[56:250]  # residues 57..250 (mature globular domain, 194 aa)

    # Align each ortholog to human mature sequence (residues 57..250) and map human_pos (57..250) -> ortholog_aa
    orth_maps: dict[str, dict[int, str]] = {"Human": {pos: human_seq[pos - 1] for pos in range(57, 251)}}
    triad_alignment_verified: dict[str, str] = {"Human": "S153/H178/D227"}
    species_summary: dict[str, dict[str, Any]] = {}

    triad_pos = [153, 178, 227]
    for sp_key, acc, org_name in ORTHOLOGS[1:]:
        a_h, a_o = nw_align(human_mature, seqs[sp_key])
        h_pos = 56
        o_pos = 0
        pos_map: dict[int, str] = {}
        o_num_map: dict[int, int] = {}
        for ch_h, ch_o in zip(a_h, a_o):
            if ch_h != "-":
                h_pos += 1
            if ch_o != "-":
                o_pos += 1
            if ch_h != "-":
                pos_map[h_pos] = ch_o
                if ch_o != "-":
                    o_num_map[h_pos] = o_pos
        orth_maps[sp_key] = pos_map
        tri_str = "/".join(f"{pos_map.get(p, '-')}{o_num_map.get(p, 0)}" for p in triad_pos)
        triad_alignment_verified[sp_key] = tri_str
        assert all(pos_map.get(p) == human_seq[p - 1] for p in triad_pos), f"Triad misaligned for {sp_key}: {tri_str}"

    # Build clpp_conservation.csv (per consensus H-pocket residue + catalytic triad + key mutant sites)
    featured_positions = sorted(set(consensus_hpocket_res) | {62, 144, 153, 178, 227})
    cons_rows: list[dict[str, Any]] = []
    bacterial_species = ["E_coli", "S_aureus", "M_tuberculosis", "B_subtilis"]
    for pos in featured_positions:
        haa = human_seq[pos - 1]
        is_triad = pos in (153, 178, 227)
        is_hpocket = pos in consensus_hpocket_res
        dom_role = hpocket_res_role[pos].most_common(1)[0][0] if pos in hpocket_res_role else ("Catalytic_Triad" if is_triad else "Gating_Mutant")
        bact_match = sum(1 for sp in bacterial_species if orth_maps[sp].get(pos) == haa)
        cons_rows.append({
            "human_resseq": pos,
            "human_aa": haa,
            "human_label": f"{AA1_TO_3[haa]}{pos}",
            "region_role": "Catalytic_Triad" if is_triad else ("H_Pocket_" + dom_role if is_hpocket else "Allosteric_Mutant_Site"),
            "n_hpocket_complexes": hpocket_res_freq.get(pos, 0),
            "mean_hpocket_bsa_a2": round(float(np.mean(hpocket_res_bsa[pos])), 2) if pos in hpocket_res_bsa else 0.0,
            "Mouse_O88696": orth_maps["Mouse"].get(pos, "-"),
            "E_coli_P0A6G7": orth_maps["E_coli"].get(pos, "-"),
            "S_aureus_Q2G036": orth_maps["S_aureus"].get(pos, "-"),
            "M_tuberculosis_P9WPC5": orth_maps["M_tuberculosis"].get(pos, "-"),
            "B_subtilis_P80244": orth_maps["B_subtilis"].get(pos, "-"),
            "bacterial_identical_of_4": bact_match,
            "bacterial_identity_pct": round(100.0 * bact_match / 4.0, 1),
        })

    with open(ROOT / "clpp_conservation.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cons_rows[0].keys()))
        w.writeheader()
        w.writerows(cons_rows)

    for sp_key, acc, org_name in ORTHOLOGS:
        glob_id = sum(1 for p in range(57, 251) if orth_maps[sp_key].get(p) == human_seq[p - 1])
        hp_id = sum(1 for p in consensus_hpocket_res if orth_maps[sp_key].get(p) == human_seq[p - 1])
        tri_id = sum(1 for p in triad_pos if orth_maps[sp_key].get(p) == human_seq[p - 1])
        div_hp = [f"{human_seq[p-1]}{p}{orth_maps[sp_key].get(p, '-')}" for p in consensus_hpocket_res if orth_maps[sp_key].get(p) != human_seq[p - 1]]
        species_summary[sp_key] = {
            "accession": acc,
            "organism": org_name,
            "source": seq_sources[sp_key],
            "triad_anchor": triad_alignment_verified[sp_key],
            "global_mature_57_250_identity_pct": round(100.0 * glob_id / 194.0, 1),
            "global_identical_of_194": glob_id,
            "hpocket_identity_pct": round(100.0 * hp_id / len(consensus_hpocket_res), 1),
            "hpocket_identical": f"{hp_id}/{len(consensus_hpocket_res)}",
            "triad_identity_pct": round(100.0 * tri_id / 3.0, 1),
            "divergent_hpocket_residues": div_hp,
        }
        print(
            f"  {sp_key:15s} ({acc}): Global={species_summary[sp_key]['global_mature_57_250_identity_pct']:5.1f}% | "
            f"H-Pocket={species_summary[sp_key]['hpocket_identity_pct']:5.1f}% ({hp_id}/{len(consensus_hpocket_res)}) | "
            f"Triad={triad_alignment_verified[sp_key]} | W146->{orth_maps[sp_key].get(146, '-')}"
        )

    print("=== Step 4: Live NCBI ClinVar CLPP Missense Variant 3D Clustering ===")
    cv_raw = fetch_clinvar_clpp()
    # Build high-resolution WT tetradecamer reference from 1TG6 (complete handle 180-204 & triad) + 6DL7 ONC coordinates aligned onto 1TG6
    ref_atoms = parsed["1TG6"]["protein_atoms"]
    ref_chains = sorted({a["chain"] for a in ref_atoms})
    ref_rings, _, _ = partition_rings({
        ch: np.mean([ca_maps["1TG6"][ch][r] for r in universal_core_res], axis=0) for ch in ref_chains
    })
    ring0 = set(ref_rings[0])
    ring1 = set(ref_rings[1])

    # Align 6DL7 chain A onto 1TG6 chain A to project canonical ONC201 H-pocket ligand atoms into 1TG6 frame
    ch_6dl7 = sorted(ca_maps["6DL7"].keys())[0]
    xyz_6dl7 = np.array([ca_maps["6DL7"][ch_6dl7][r] for r in universal_core_res], dtype=np.float64)
    _, R_6to1, p_6, q_1 = kabsch_rmsd(xyz_6dl7, ref_core_xyz)

    # Project all 7 ONC ligands of 6DL7 onto ring0 of 1TG6 (using per-chain transforms for exact multi-pocket coverage)
    # Simpler & exact: align each 1TG6 chain onto 6DL7 chain A's neighboring ligand frame, or map ring0 of 6DL7 onto ring0 of 1TG6!
    # Map 6DL7 7-mer C-alphas onto 1TG6 ring0 C-alphas directly for exact rigid-body ring superposition!
    # Match each 6DL7 chain to closest 1TG6 ring0 chain after single-chain align
    ch_a_1tg6 = ref_rings[0][0]
    xyz_1a = np.array([ca_maps["1TG6"][ch_a_1tg6][r] for r in universal_core_res], dtype=np.float64)
    _, R0, p0, q0 = kabsch_rmsd(xyz_6dl7, xyz_1a)
    onc_all_coords = []
    for inst_atoms in parsed["6DL7"]["ligand_instances"].values():
        arr = np.array([a["coord"] for a in inst_atoms], dtype=np.float64)
        onc_all_coords.append((arr - p0) @ R0.T + q0)
    onc_xyz_in_1tg6 = np.vstack(onc_all_coords)

    # Precompute heavy-atom coordinates by residue in 1TG6 chain A (ref_ch = ref_rings[0][0]) and oligomer landmarks
    ref_ch0 = ref_rings[0][0]
    res_atoms_ch0: dict[int, np.ndarray] = {}
    for rseq in sorted({a["resseq"] for a in ref_atoms if a["chain"] == ref_ch0}):
        res_atoms_ch0[rseq] = np.array([a["coord"] for a in ref_atoms if a["chain"] == ref_ch0 and a["resseq"] == rseq], dtype=np.float64)

    triad_atoms_ch0 = np.array([a["coord"] for a in ref_atoms if a["chain"] == ref_ch0 and a["resseq"] in (153, 178, 227)], dtype=np.float64)
    handle_atoms_all = np.array([a["coord"] for a in ref_atoms if a["resseq"] in range(180, 205)], dtype=np.float64)
    other_chains_atoms = np.array([a["coord"] for a in ref_atoms if a["chain"] != ref_ch0], dtype=np.float64)
    opposing_ring_atoms = np.array([a["coord"] for a in ref_atoms if a["chain"] in ring1], dtype=np.float64)
    same_ring_neighbor_atoms = np.array([a["coord"] for a in ref_atoms if a["chain"] in (ring0 - {ref_ch0})], dtype=np.float64)

    # Also compute H-pocket residue distances directly in 6DL7 (where ONC is native!) for all residues resolved in 6DL7
    ch0_6dl7 = sorted(ca_maps["6DL7"].keys())[0]
    onc_native_xyz = np.array([a["coord"] for inst in parsed["6DL7"]["ligand_instances"].values() for a in inst], dtype=np.float64)
    res_atoms_6dl7_ch0: dict[int, np.ndarray] = {}
    for rseq in sorted({a["resseq"] for a in parsed["6DL7"]["protein_atoms"] if a["chain"] == ch0_6dl7}):
        res_atoms_6dl7_ch0[rseq] = np.array(
            [a["coord"] for a in parsed["6DL7"]["protein_atoms"] if a["chain"] == ch0_6dl7 and a["resseq"] == rseq],
            dtype=np.float64,
        )

    def min_dist_arr(A: np.ndarray, B: np.ndarray) -> float:
        return float(np.min(np.sqrt(np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2))))

    missense_re = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
    aa3_norm = {k.capitalize(): v for k, v in AA3_TO_1.items()}

    parsed_variants: dict[str, dict[str, Any]] = {}
    cls_priority = {"Pathogenic_LP": 4, "Conflicting": 3, "VUS": 2, "Benign_LB": 1, "Other": 0}
    raw_missense_hits = 0

    for rec in cv_raw:
        title = str(rec.get("title") or "")
        m = missense_re.search(title)
        if not m:
            continue
        wt3, pos_s, mut3 = m.group(1), m.group(2), m.group(3)
        if wt3 not in aa3_norm or mut3 not in aa3_norm or wt3 == mut3:
            continue
        pos = int(pos_s)
        if pos < 1 or pos > len(human_seq) or human_seq[pos - 1] != aa3_norm[wt3]:
            continue
        raw_missense_hits += 1
        gc_obj = rec.get("germline_classification") or rec.get("clinical_significance") or {}
        gc_desc = str(gc_obj.get("description") or "")
        cls = classify_clinvar_germline(gc_desc)
        if cls == "Other":
            continue

        hgvs_p = f"p.{wt3}{pos}{mut3}"
        # Keep highest-priority classification if duplicate variant records exist
        if hgvs_p in parsed_variants and cls_priority[parsed_variants[hgvs_p]["clin_class"]] >= cls_priority[cls]:
            continue

        resolved_1tg6 = pos in res_atoms_ch0
        d_triad = round(min_dist_arr(res_atoms_ch0[pos], triad_atoms_ch0), 2) if resolved_1tg6 else ""
        d_opposing_ring = round(min_dist_arr(res_atoms_ch0[pos], opposing_ring_atoms), 2) if resolved_1tg6 else ""
        d_same_ring = round(min_dist_arr(res_atoms_ch0[pos], same_ring_neighbor_atoms), 2) if resolved_1tg6 else ""
        d_any_interface = round(min_dist_arr(res_atoms_ch0[pos], other_chains_atoms), 2) if resolved_1tg6 else ""
        d_handle = round(min_dist_arr(res_atoms_ch0[pos], handle_atoms_all), 2) if resolved_1tg6 else ""

        if pos in res_atoms_6dl7_ch0:
            d_hpocket = round(min_dist_arr(res_atoms_6dl7_ch0[pos], onc_native_xyz), 2)
        elif resolved_1tg6:
            d_hpocket = round(min_dist_arr(res_atoms_ch0[pos], onc_xyz_in_1tg6), 2)
        else:
            d_hpocket = ""

        d_functional_core = ""
        if resolved_1tg6 and d_hpocket != "":
            d_functional_core = round(min(float(d_triad), float(d_opposing_ring), float(d_hpocket)), 2)

        region_tag = (
            "MTS_Signal_1_56" if pos <= 56 else
            "N_Term_Gate_57_74" if pos <= 74 else
            "Handle_Region_180_204" if 180 <= pos <= 204 else
            "C_Term_Tail_251_277" if pos >= 251 else
            "Globular_Core_75_250"
        )

        parsed_variants[hgvs_p] = {
            "clinvar_uid": str(rec.get("uid") or ""),
            "hgvs_p": hgvs_p,
            "resseq": pos,
            "wt_aa": aa3_norm[wt3],
            "mut_aa": aa3_norm[mut3],
            "clin_class": cls,
            "germline_description": gc_desc,
            "region": region_tag,
            "resolved_in_3d": resolved_1tg6,
            "dist_triad_a": d_triad,
            "dist_hpocket_onc_a": d_hpocket,
            "dist_same_ring_iface_a": d_same_ring,
            "dist_opposing_ring_iface_a": d_opposing_ring,
            "dist_any_olig_iface_a": d_any_interface,
            "dist_handle_180_204_a": d_handle,
            "min_dist_functional_axis_a": d_functional_core,
            "is_consensus_hpocket": pos in consensus_hpocket_res,
        }

    clinvar_rows = sorted(parsed_variants.values(), key=lambda x: (x["resseq"], x["hgvs_p"]))
    with open(ROOT / "clpp_clinvar_3d.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clinvar_rows[0].keys()))
        w.writeheader()
        w.writerows(clinvar_rows)

    # Compute background globular-core residue distances (all resolved residues in 1TG6 chain A)
    bg_res_dists: dict[int, dict[str, float]] = {}
    for rseq, r_xyz in res_atoms_ch0.items():
        d_tri = min_dist_arr(r_xyz, triad_atoms_ch0)
        d_opp = min_dist_arr(r_xyz, opposing_ring_atoms)
        d_ol = min_dist_arr(r_xyz, other_chains_atoms)
        d_hnd = min_dist_arr(r_xyz, handle_atoms_all)
        if rseq in res_atoms_6dl7_ch0:
            d_hp = min_dist_arr(res_atoms_6dl7_ch0[rseq], onc_native_xyz)
        else:
            d_hp = min_dist_arr(r_xyz, onc_xyz_in_1tg6)
        bg_res_dists[rseq] = {
            "dist_triad_a": d_tri,
            "dist_hpocket_onc_a": d_hp,
            "dist_any_olig_iface_a": d_ol,
            "dist_opposing_ring_iface_a": d_opp,
            "dist_handle_180_204_a": d_hnd,
            "min_dist_functional_axis_a": min(d_tri, d_opp, d_hp),
        }

    # Count Benign/LB records dynamically (never hard-code 0 missense!)
    n_benign_lb_all_records = sum(
        1 for rec in cv_raw
        if classify_clinvar_germline(str(((rec.get("germline_classification") or rec.get("clinical_significance") or {}).get("description")) or "")) == "Benign_LB"
    )
    n_benign_lb_missense_variants = sum(1 for r in clinvar_rows if r["clin_class"] == "Benign_LB")
    n_benign_lb_non_missense_records = n_benign_lb_all_records - n_benign_lb_missense_variants
    resolved_3d_res_range = f"{min(res_atoms_ch0.keys())}-{max(res_atoms_ch0.keys())}"

    def _bh_fdr(pvals: list[float]) -> list[float]:
        n = len(pvals)
        if n == 0:
            return []
        order = np.argsort(pvals)
        q = np.empty(n, dtype=np.float64)
        prev = 1.0
        for rank_idx in range(n - 1, -1, -1):
            i = int(order[rank_idx])
            rank = rank_idx + 1
            val = min(prev, float(pvals[i]) * n / rank)
            q[i] = min(1.0, max(0.0, val))
            prev = q[i]
        return [float(x) for x in q]

    # Statistical clustering tests:
    # - Single pre-specified primary test: 3D-resolved domain enrichment (1TG6 resolved residues 57-257) of P/LP vs VUS
    # - Mature-core (57-250) sensitivity check reported explicitly alongside 3D-resolved (57-257)
    # - All secondary H-pocket / triad / interface / handle proximity tests explicitly labeled exploratory with BH-FDR q-values
    def run_clustering_battery(rows_subset: list[dict[str, Any]], label: str) -> dict[str, Any]:
        plp = [r for r in rows_subset if r["clin_class"] == "Pathogenic_LP" and r["resolved_in_3d"]]
        blb = [r for r in rows_subset if r["clin_class"] == "Benign_LB" and r["resolved_in_3d"]]
        vus = [r for r in rows_subset if r["clin_class"] == "VUS" and r["resolved_in_3d"]]

        all_plp = [r for r in rows_subset if r["clin_class"] == "Pathogenic_LP"]
        all_blb = [r for r in rows_subset if r["clin_class"] == "Benign_LB"]
        all_vus = [r for r in rows_subset if r["clin_class"] == "VUS"]

        in_3d_plp = len(plp)
        out_3d_plp = len(all_plp) - in_3d_plp
        in_3d_vus = len(vus)
        out_3d_vus = len(all_vus) - in_3d_vus
        or_3d_v, p_3d_v = stats.fisher_exact([[in_3d_plp, out_3d_plp], [in_3d_vus, out_3d_vus]], alternative="two-sided")

        # Distinguish mature core (57-250) from full 3D-resolved span (57-257 in 1TG6)
        in_mcore_plp = sum(1 for r in all_plp if 57 <= int(r["resseq"]) <= 250)
        out_mcore_plp = len(all_plp) - in_mcore_plp
        in_mcore_vus = sum(1 for r in all_vus if 57 <= int(r["resseq"]) <= 250)
        out_mcore_vus = len(all_vus) - in_mcore_vus
        or_mcore_v, p_mcore_v = stats.fisher_exact([[in_mcore_plp, out_mcore_plp], [in_mcore_vus, out_mcore_vus]], alternative="two-sided")

        plp_res_set = {r["resseq"] for r in plp}
        bg_non_plp = [v for k, v in bg_res_dists.items() if k not in plp_res_set]

        out: dict[str, Any] = {
            "level": label,
            "n_total": {"Pathogenic_LP": len(all_plp), "Benign_LB": len(all_blb), "VUS": len(all_vus)},
            "n_resolved_3d": {"Pathogenic_LP": len(plp), "Benign_LB": len(blb), "VUS": len(vus)},
            "resolved_3d_res_range": resolved_3d_res_range,
            "primary_prespecified_test": {
                "name": f"3D_resolved_domain_enrichment_PLP_vs_VUS ({resolved_3d_res_range})",
                "test_tier": "primary_prespecified",
                "table_2x2": [[in_3d_plp, out_3d_plp], [in_3d_vus, out_3d_vus]],
                "plp_in_3d_pct": round(100.0 * in_3d_plp / len(all_plp), 1) if all_plp else 0.0,
                "vus_in_3d_pct": round(100.0 * in_3d_vus / len(all_vus), 1) if all_vus else 0.0,
                "odds_ratio_str": "Inf" if math.isinf(or_3d_v) else f"{or_3d_v:.2f}",
                "fisher_p": float(p_3d_v),
            },
            "mature_core_57_250_sensitivity": {
                "name": "Mature_core_57_250_enrichment_PLP_vs_VUS",
                "table_2x2": [[in_mcore_plp, out_mcore_plp], [in_mcore_vus, out_mcore_vus]],
                "plp_in_mature_core_pct": round(100.0 * in_mcore_plp / len(all_plp), 1) if all_plp else 0.0,
                "vus_in_mature_core_pct": round(100.0 * in_mcore_vus / len(all_vus), 1) if all_vus else 0.0,
                "odds_ratio_str": "Inf" if math.isinf(or_mcore_v) else f"{or_mcore_v:.2f}",
                "fisher_p": float(p_mcore_v),
            },
            "globular_core_enrichment_plp_vs_vus": {
                "table_2x2": [[in_3d_plp, out_3d_plp], [in_3d_vus, out_3d_vus]],
                "plp_in_core_pct": round(100.0 * in_3d_plp / len(all_plp), 1) if all_plp else 0.0,
                "vus_in_core_pct": round(100.0 * in_3d_vus / len(all_vus), 1) if all_vus else 0.0,
                "odds_ratio_str": "Inf" if math.isinf(or_3d_v) else f"{or_3d_v:.2f}",
                "fisher_p": float(p_3d_v),
            },
            "exploratory_secondary_note": "All 3D spatial proximity metrics (H-pocket, catalytic triad, oligomer interfaces, handle, functional axis) are exploratory secondary tests with BH-FDR correction applied within each comparison family (18 tests: 6 metrics x [MWU, Fisher<=5A, Fisher<=8A]).",
            "metrics": {},
        }

        vus_p_refs: list[tuple[str, str, float]] = []
        bg_p_refs: list[tuple[str, str, float]] = []

        for mkey in ("dist_triad_a", "dist_hpocket_onc_a", "dist_any_olig_iface_a", "dist_opposing_ring_iface_a", "dist_handle_180_204_a", "min_dist_functional_axis_a"):
            vp = [float(r[mkey]) for r in plp if r[mkey] != ""]
            vv = [float(r[mkey]) for r in vus if r[mkey] != ""]
            vbg = [float(d[mkey]) for d in bg_non_plp]
            entry: dict[str, Any] = {
                "test_tier": "exploratory_secondary",
                "plp_median_a": round(float(np.median(vp)), 2) if vp else None,
                "vus_median_a": round(float(np.median(vv)), 2) if vv else None,
                "bg_core_median_a": round(float(np.median(vbg)), 2) if vbg else None,
            }
            if len(vp) >= 2 and len(vv) >= 2:
                _, p_mw_v = stats.mannwhitneyu(vp, vv, alternative="two-sided")
                entry["mwu_plp_vs_vus_p"] = float(p_mw_v)
                vus_p_refs.append((mkey, "mwu", float(p_mw_v)))
                for thr in (5.0, 8.0):
                    a = sum(1 for x in vp if x <= thr)
                    b = len(vp) - a
                    c = sum(1 for x in vv if x <= thr)
                    d = len(vv) - c
                    od, pf = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
                    fk = f"fisher_{int(thr)}a_plp_vs_vus"
                    entry[fk] = {
                        "table": [[a, b], [c, d]],
                        "or": "Inf" if math.isinf(od) else round(float(od), 2),
                        "p": float(pf),
                    }
                    vus_p_refs.append((mkey, fk, float(pf)))
            if len(vp) >= 2 and len(vbg) >= 2:
                _, p_mw_bg = stats.mannwhitneyu(vp, vbg, alternative="two-sided")
                entry["mwu_plp_vs_bg_p"] = float(p_mw_bg)
                bg_p_refs.append((mkey, "mwu_bg", float(p_mw_bg)))
                for thr in (5.0, 8.0):
                    a = sum(1 for x in vp if x <= thr)
                    b = len(vp) - a
                    c = sum(1 for x in vbg if x <= thr)
                    d = len(vbg) - c
                    od, pf = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
                    fk = f"fisher_{int(thr)}a_plp_vs_bg"
                    entry[fk] = {
                        "table": [[a, b], [c, d]],
                        "or": "Inf" if math.isinf(od) else round(float(od), 2),
                        "p": float(pf),
                    }
                    bg_p_refs.append((mkey, fk, float(pf)))
            out["metrics"][mkey] = entry

        # Apply BH-FDR across the 18 exploratory P/LP-vs-VUS spatial tests (and separately across 18 P/LP-vs-BG tests)
        if vus_p_refs:
            qv = _bh_fdr([x[2] for x in vus_p_refs])
            for (mkey, tk, _), qval in zip(vus_p_refs, qv):
                if tk == "mwu":
                    out["metrics"][mkey]["mwu_plp_vs_vus_bh_fdr_q"] = round(qval, 4)
                else:
                    out["metrics"][mkey][tk]["bh_fdr_q"] = round(qval, 4)
        if bg_p_refs:
            qb = _bh_fdr([x[2] for x in bg_p_refs])
            for (mkey, tk, _), qval in zip(bg_p_refs, qb):
                if tk == "mwu_bg":
                    out["metrics"][mkey]["mwu_plp_vs_bg_bh_fdr_q"] = round(qval, 4)
                else:
                    out["metrics"][mkey][tk]["bh_fdr_q"] = round(qval, 4)
        return out

    # Unique residue-level deduplication (prioritizing Pathogenic_LP > Conflicting > VUS > Benign_LB)
    by_res: dict[int, dict[str, Any]] = {}
    for r in clinvar_rows:
        pos = r["resseq"]
        if pos not in by_res or cls_priority[r["clin_class"]] > cls_priority[by_res[pos]["clin_class"]]:
            by_res[pos] = r
    unique_res_rows = [by_res[k] for k in sorted(by_res.keys())]

    clinvar_stats_variant = run_clustering_battery(clinvar_rows, "variant_level")
    clinvar_stats_residue = run_clustering_battery(unique_res_rows, "unique_residue_level")

    # Flag high-risk 3D VUS directly contacting H-pocket (<=5.0 A) or Catalytic Triad (<=5.0 A)
    high_risk_vus = [
        {
            "hgvs_p": r["hgvs_p"],
            "resseq": r["resseq"],
            "dist_hpocket_onc_a": r["dist_hpocket_onc_a"],
            "dist_triad_a": r["dist_triad_a"],
            "dist_any_olig_iface_a": r["dist_any_olig_iface_a"],
            "is_consensus_hpocket": r["is_consensus_hpocket"],
        }
        for r in clinvar_rows
        if r["clin_class"] == "VUS" and r["resolved_in_3d"]
        and (float(r["dist_hpocket_onc_a"]) <= 5.0 or float(r["dist_triad_a"]) <= 5.0)
    ]

    print(f"ClinVar CLPP single-gene records fetched: {len(cv_raw)} | Non-missense Benign/LB: {n_benign_lb_non_missense_records} ({n_benign_lb_missense_variants} missense) | Unique missense variants mapped to Q16740: {len(clinvar_rows)} | Unique residues: {len(unique_res_rows)}")
    print("  Variant-level counts:", clinvar_stats_variant["n_total"], "| Resolved 3D:", clinvar_stats_variant["n_resolved_3d"])
    print("  Primary pre-specified test (3D-resolved 57-257 P/LP vs VUS):", clinvar_stats_variant["primary_prespecified_test"])
    print("  Mature-core (57-250) sensitivity (P/LP vs VUS):", clinvar_stats_variant["mature_core_57_250_sensitivity"])
    print(f"  High-risk 3D VUS (<=5 A to H-pocket or Triad): n={len(high_risk_vus)} -> {[v['hgvs_p'] for v in high_risk_vus]}")
    for mk, mv in clinvar_stats_variant["metrics"].items():
        print(f"    {mk:28s}: P/LP med={mv['plp_median_a']}A, VUS med={mv['vus_median_a']}A (MWU p={mv.get('mwu_plp_vs_vus_p'):.4g}, BH-q={mv.get('mwu_plp_vs_vus_bh_fdr_q')}), BG med={mv['bg_core_median_a']}A")

    # Check specific pathogenic missense variants list
    plp_list = [
        {
            "hgvs_p": r["hgvs_p"],
            "resseq": r["resseq"],
            "region": r["region"],
            "resolved_in_3d": r["resolved_in_3d"],
            "dist_triad_a": r["dist_triad_a"],
            "dist_hpocket_onc_a": r["dist_hpocket_onc_a"],
            "dist_any_olig_iface_a": r["dist_any_olig_iface_a"],
            "dist_opposing_ring_iface_a": r["dist_opposing_ring_iface_a"],
        }
        for r in clinvar_rows if r["clin_class"] == "Pathogenic_LP"
    ]

    # Compile comprehensive audit JSON
    audit_json = {
        "target": {"gene": "CLPP", "uniprot": "Q16740", "refseq": "NM_006012.4", "length_aa": len(human_seq)},
        "corpus_size": len(STRUCTURES),
        "universal_core_ca_count": len(universal_core_res),
        "universal_core_res_range": f"{universal_core_res[0]}-{universal_core_res[-1]}",
        "rcsb_metadata": rcsb_meta,
        "sasa_convergence_160_vs_960": {
            "max_abs_diff_a2": round(max(c["abs_diff_a2"] for c in convergence_checks), 3),
            "max_rel_diff_pct": round(max(c["rel_diff_pct"] for c in convergence_checks), 3),
            "max_voronoi_closure_err_a2": max(c["voronoi_closure_err_a2"] for c in convergence_checks),
            "per_structure": convergence_checks,
        },
        "monomer_vs_oligomer_ablation": monomer_ablation_list,
        "consensus_hpocket_residues": [
            {
                "resseq": r,
                "label": f"{AA1_TO_3[human_seq[r-1]]}{r}",
                "dominant_subunit": hpocket_res_role[r].most_common(1)[0][0],
                "n_complexes_of_10": hpocket_res_freq[r],
                "mean_bsa_a2": round(float(np.mean(hpocket_res_bsa[r])), 2),
            }
            for r in consensus_hpocket_res
        ],
        "c144r_rescue_audit": c144r_rescue_audit,
        "heptamer_vs_tetradecamer_audit": hept_vs_tetra_audit,
        "per_structure_geometry_details": per_struct_details,
        "cross_species_conservation": species_summary,
        "clinvar_3d_audit": {
            "total_single_gene_records": len(cv_raw),
            "n_benign_lb_all_records": n_benign_lb_all_records,
            "n_benign_lb_non_missense_records": n_benign_lb_non_missense_records,
            "n_benign_lb_missense_variants": n_benign_lb_missense_variants,
            "resolved_3d_res_range": resolved_3d_res_range,
            "unique_missense_variants": len(clinvar_rows),
            "unique_missense_residues": len(unique_res_rows),
            "variant_level_stats": clinvar_stats_variant,
            "unique_residue_level_stats": clinvar_stats_residue,
            "pathogenic_lp_missense_list": plp_list,
            "high_risk_vus_5a": high_risk_vus,
        },
    }
    (ROOT / "clpp_forensics_audit.json").write_text(json.dumps(audit_json, indent=2), encoding="utf-8")
    print("\n[DONE] Wrote clpp_sasa_summary.csv, clpp_pocket_contacts.csv, clpp_conservation.csv, clpp_clinvar_3d.csv, clpp_forensics_audit.json")


if __name__ == "__main__":
    main()
