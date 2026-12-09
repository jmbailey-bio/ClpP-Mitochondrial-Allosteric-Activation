# Bidirectional Inter-Subunit Allosteric Gating, Human Genetics, and Post-Approval Pharmacovigilance of Human Mitochondrial ClpP

Passed internal AI review (2026-12-07).

[![Verified Reproducible](https://github.com/jmbailey-bio/ClpP-Mitochondrial-Allosteric-Activation/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/ClpP-Mitochondrial-Allosteric-Activation/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24950965.svg)](https://doi.org/10.5281/zenodo.24950965)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Jacob M. Bailey (Independent Researcher)  
**ORCID:** [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)  
**Date:** December 7, 2026  
**Zenodo Preprint DOI:** [10.5281/zenodo.24950965](https://doi.org/10.5281/zenodo.24950965)  
**Preprint Manuscript:** [ClpP_Mitochondrial_Allosteric_Activation_Preprint.pdf](ClpP_Mitochondrial_Allosteric_Activation_Preprint.pdf) ([Markdown source](ClpP_Mitochondrial_Allosteric_Activation_Preprint.md))

---

## Executive Summary

This open, fully reproducible computational study integrates 16 biological-assembly structures of human mitochondrial ClpP (UniProt Q16740; 1.90–3.40 Å), six-species (four-phyla) ortholog conservation, live NCBI ClinVar and Open Targets Platform v4 human genetics, ClinicalTrials.gov API v2 pipeline auditing, eight-quarter globally deduplicated FDA CDER FAERS pharmacovigilance (2024Q4–2026Q3; 2,881,294 cases), and symmetrical dimer-restrained RDKit analog screening:

1. **Obligate Inter-Subunit H-Pocket & Two-Step Gating:** Exact Voronoi-additive 160-point Shrake–Rupley SASA (0.00 Å² closure error; ≤2.05% deviation vs 960-point grids across all 12 ligand-bound structures) shows that all 10 H-pocket modulators bury **39.7%–46.5%** of their solvent-accessible surface against adjacent Subunit B (0.0 Å² opposing-ring burial; 34.2%–43.7% missed by monomer-only SASA), peaking at **46.5%** for the sub-stoichiometric (2/7) heptamer-trapping inhibitor OICR-18704 (PDB 9XYH; mean His178–Asp227 Cα = 6.29 Å, range 5.98–6.44 Å). H-pocket activators (nine structures, eight unique ligands) widen the **Ile75** axial collar from 31.29–32.67 Å to 33.51–35.11 Å and restore wild-type collar geometry in Perrault syndrome C144R (+1.69 Å, PDB 9PN7 → 9PNC, 34.52 Å matching WT 7UVR, while disordering the N-terminal gate 9.0 → 0.9), whereas active-site occupancy (PDB 1TG6 FME [277.1 Å², 0% Subunit B] and 9DW3 BO2 [432.0 Å², 0% Subunit B]) orders all 25 handle residues and aligns Ser153–His178–Asp227 (2.63–2.70 Å).
2. **Cross-Species Selectivity & Human Genetics:** Consensus H-pocket identity drops from 100.0% (18/18) in mouse to 50.0%–55.6% across *E. coli*, *S. aureus*, *M. tuberculosis* ClpP1, and *B. subtilis* (anchored by human Trp146 → bacterial Ile/Tyr). Live ClinVar dynamically yields 0 Benign/LB missense variants (all 117 Benign/LB entries are synonymous/non-coding), primary pre-specified enrichment of Pathogenic/LP missense variants inside the 3D-resolved domain (residues 57–257: 8/8 [100.0%] vs 39/68 [57.4%] VUS, Fisher *p* = 0.0208; mature core 57–250: 8/8 vs 37/68 [54.4%], *p* = 0.0181), exploratory H-pocket proximity (median 7.89 Å vs 14.87 Å, Mann–Whitney *p* = 0.0507, BH-FDR *q* = 0.440), exploratory catalytic-triad ≤8 Å depletion (0/8 vs 15/39, *p* = 0.0420), and 7 high-risk 3D VUS including invariant triad mutations p.Ser153Ile and p.His178Arg. Open Targets contrasts *CLPP* heterozygous LoF tolerance (gnomAD v4 LOEUF 0.800, 0 safety records) against *DRD2* (47 records / 42 unique events) and *DRD3* (9 records / 9 unique events).
3. **Clinical Pipeline & Exploratory Post-Approval FAERS:** All 31 registered ClpP interventional oncology trials (2,469 participants; excluding 3 expanded-access ONC201 protocols) evaluate basic-amine imipridones (27 ONC201/dordaviprone, 4 ONC206/JZP3507 [3 CNS + 1 PCPG]; 13 Glioma/CNS trials = 1,867 [75.6%] enrollment; 12 Solid/Neuroendocrine = 453; 6 AML/Heme = 149; 10 combination [with NCT05009992 spanning both radiotherapy and paxalisib] / 21 monotherapy). Across 49 testable FAERS comparisons partitioned into 3 separate BH-FDR families, glioma-restricted dordaviprone (n = 98 PS cases) shows lower reporting odds of myelosuppression vs temozolomide (ROR 0.16, *q* = 6.75 × 10⁻⁴) and hepatotoxicity vs vorasidenib (Haldane ROR 0.01, *q* = 6.06 × 10⁻¹³), yields 0/7 FDR-significant contrasts on the UTI negative control, and records **0/98** strict ECG QT-prolongation reports alongside two confounded broad syncope/bradycardia reports (Haldane ROR 51.27 vs TMZ, *q* = 0.0423) and FDA Modeyso SPL Section 5.2 QTc monitoring (6% >60 ms, 1.2% >500 ms; mean ΔQTcF 11.8 ms at 1.2× MRD).
4. **Non-Basic & Attenuated CNS-Optimized Analog Hypotheses:** Correcting the 6DL7 CCD ONC aromatization artifact (MW 384.48 vs true FDA dordaviprone free base MW 386.50, C₂₄H₂₆N₄O), 8/9 (88.9%) co-crystallized H-pocket benchmarks retain a strong basic aliphatic amine (pKa ≥ 7.6). Eight computationally generated and rigid-dimer-screened matched-pair hypotheses (6 fully neutral pKa ≤ 4.5 + 2 basicity-attenuated dihydroimidazoline cores pKa 6.5) eliminate this alert, satisfy PAINS = 0, Brenk = 0, and TPSA ≤ 82.2 Å², achieve exact Wager Pfizer CNS MPO scores of **4.32–5.29** (mean 4.83), and exhibit no heavy-atom pairs <2.50 Å and zero non-H-bond contacts <2.80 Å after symmetrical constrained 6-DOF dimer relaxation.

---

## Repository Contents & Reproducibility

Every script is self-contained, portable (zero hardcoded local paths), and caches live API/PDB/FAERS downloads in `.cache/`:

| Script | Tracked Empirical Outputs |
| :--- | :--- |
| `pdb_clpp_allosteric_sasa.py` | `clpp_sasa_summary.csv`, `clpp_pocket_contacts.csv`, `clpp_conservation.csv`, `clpp_clinvar_3d.csv`, `clpp_forensics_audit.json` |
| `clinical_genetics_clpp_audit.py` | `clpp_clinical_trials.csv`, `clpp_clinical_trials_summary.json`, `clpp_opentargets_constraint.csv`, `clpp_opentargets_summary.json` |
| `faers_clpp_safety.py` | `faers_clpp_context_results.csv`, `faers_clpp_label_audit.csv`, `faers_clpp_audit.json` |
| `validate_clpp_analogs_rdkit.py` | `clpp_benchmarks_rdkit.csv`, `clpp_analogs_rdkit.csv`, `clpp_rdkit_3d_audit.json` |
| `make_clpp_figures.py` | `figures/Figure1..4*.png` (300-DPI, read strictly from tracked CSV/JSON outputs) |
| `build_pdf.py` | `ClpP_Mitochondrial_Allosteric_Activation_Preprint.pdf` (Headless Chrome + PyMuPDF) |

### Running the Full Pipeline

```bash
uv run --python 3.12 --with numpy --with scipy --with requests pdb_clpp_allosteric_sasa.py
uv run --python 3.12 --with numpy --with scipy --with pandas --with requests clinical_genetics_clpp_audit.py
uv run --python 3.12 --with numpy --with scipy --with pandas --with requests faers_clpp_safety.py
uv run --python 3.12 --with numpy --with scipy --with requests --with rdkit validate_clpp_analogs_rdkit.py
uv run --python 3.12 --with numpy --with pandas --with matplotlib --with rdkit make_clpp_figures.py
uv run --python 3.12 --with markdown --with pymupdf build_pdf.py
```

---

## Citation

If you use these datasets, scripts, or structural/pharmacovigilance analyses, please cite using [CITATION.cff](CITATION.cff).

## Disclaimer

This repository presents a retrospective computational, structural bioinformatics, and public-database pharmacovigilance analysis strictly for academic research. It does not constitute clinical or medical advice, dosing guidance, or experimental wet-lab synthesis protocols.
