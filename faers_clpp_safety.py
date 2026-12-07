#!/usr/bin/env python3
"""8-Quarter Official FDA CDER FAERS (2024Q4-2026Q3) & DailyMed SPL Safety Audit
for Dordaviprone (Modeyso / ONC201), Glioma Comparators, and Orthosteric Bortezomib.

Portable, zero-hardcoded-path pharmacovigilance pipeline:
  1. Reads official FDA CDER FAERS ASCII ZIP archives (2024Q4..2026Q3) from
     .cache/faers_ascii/, auto-downloading from https://fis.fda.gov/content/Exports/
     if any quarter is absent.
  2. Deduplicates DEMO rows globally to unique caseid (latest caseversion, tie-break
     fda_dt then primaryid) and purges all FDA-deleted caseids from DELETED/DELETE*.txt.
  3. Restricts strictly to Primary Suspect (role_cod == 'PS') reports for:
       - DORDAVIPRONE (dordaviprone / Modeyso / ONC201 / TIC10)
       - VORASIDENIB (vorasidenib / Voranigo)
       - TEMOZOLOMIDE (temozolomide / Temodar / Temodal)
       - LOMUSTINE (lomustine / Gleostine / CeeNU)
       - BORTEZOMIB (bortezomib / Velcade)
     and links INDI strictly on (primaryid, indi_drug_seq == ps_drug_seq) to define
     both All_Indications and Glioma_CNS_Tumor_Only strata.
  4. Tests 7 pre-specified MedDRA Preferred Term clusters (6 mechanistic oncology/CNS/
     cardiac/proteostasis clusters—explicitly labeling the broad cardiac cluster
     QTc_Arrhythmia_Syncope—plus 1 designated negative control: Urinary Tract Infection)
     across 4 active-comparator contrasts x 2 indication strata, excluding the 7
     degenerate N=0 Bortezomib-Glioma rows from multiplicity adjustments (49 testable
     tests partitioned into 3 separate pre-specified BH-FDR families:
       - Dordaviprone_Glioma_CNS (m = 21)
       - Dordaviprone_All_Indications (m = 21)
       - Bortezomib_PositiveControl_All (m = 7)
     plus a strict ECG-QT-specific sensitivity analysis excluding SYNCOPE/BRADYCARDIA/
     SINUS BRADYCARDIA and case-level confounding audit of the 2 broad cardiac cases).
  5. Audits live FDA DailyMed SPL XML (LOINC 34066-1 Boxed Warning and 43685-7 Warnings
     & Precautions) + OpenFDA drug label fallback (strict NOT_FOUND->0 vs RuntimeError)
     using structured Section 5 subheaders and word-bounded (\b) regexes, cleanly
     annotating Modeyso Section 5.2 QTc Interval Prolongation and Velcade Section 5.3
     Cardiac Toxicity.

IMPORTANT EPISTEMOLOGICAL BOUNDARY:
  Spontaneous FAERS disproportionality cannot establish causality or estimate true
  clinical incidence (exposure denominators are absent; post-approval Weber/notoriety
  effects apply to newly approved 2024-2025 glioma agents vorasidenib and dordaviprone).

Outputs:
  - faers_clpp_context_results.csv
  - faers_clpp_label_audit.csv
  - faers_clpp_audit.json

Run via:
  uv run --python 3.12 --with numpy --with scipy --with pandas --with requests faers_clpp_safety.py
"""

from __future__ import annotations

import io
import json
import math
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
FAERS_DIR = CACHE_DIR / "faers_ascii"
LABEL_CACHE = CACHE_DIR / "dailymed"
FAERS_DIR.mkdir(parents=True, exist_ok=True)
LABEL_CACHE.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ClpP-Mitochondrial-Allosteric-Activation/1.0 (academic-research)"})

QUARTERS = ["2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]

DRUG_SYNONYMS: dict[str, set[str]] = {
    "DORDAVIPRONE": {"DORDAVIPRONE", "DORDAVIPRONE HYDROCHLORIDE", "MODEYSO", "ONC201", "ONC-201", "TIC10", "TIC-10"},
    "VORASIDENIB": {"VORASIDENIB", "VORASIDENIB CITRATE", "VORANIGO"},
    "TEMOZOLOMIDE": {"TEMOZOLOMIDE", "TEMODAR", "TEMODAL"},
    "LOMUSTINE": {"LOMUSTINE", "GLEOSTINE", "CEENU"},
    "BORTEZOMIB": {"BORTEZOMIB", "VELCADE", "BORUZU"},
}

INVESTIGATIONAL_CLPP_TOKENS = {"ONC206", "ONC-206", "ONC212", "ONC-212", "TR-107", "TR107", "TR-65", "TR65"}

GLIOMA_CNS_INDICATION_PATTERNS = [
    "GLIOMA",
    "GLIOBLASTOMA",
    "ASTROCYTOMA",
    "OLIGODENDROGLIOMA",
    "EPENDYMOMA",
    "MEDULLOBLASTOMA",
    "PONTINE",
    "DIPG",
    "DIFFUSE MIDLINE",
    "BRAIN NEOPLASM",
    "BRAIN CANCER",
    "BRAIN TUMOUR",
    "BRAIN TUMOR",
    "CENTRAL NERVOUS SYSTEM NEOPLASM",
    "MALIGNANT NEOPLASM OF BRAIN",
    "GLIOSARCOMA",
    "NEUROGLIAL",
    "CHOROID PLEXUS",
    "PINEOBLASTOMA",
    "MENINGIOMA",
    "CNS TUMOUR",
    "CNS TUMOR",
]

# 7 pre-specified MedDRA Preferred Term clusters (exact uppercase MedDRA PT strings)
AE_CLUSTERS: dict[str, set[str]] = {
    "QTc_Arrhythmia_Syncope": {
        "ELECTROCARDIOGRAM QT PROLONGED",
        "LONG QT SYNDROME",
        "TORSADE DE POINTES",
        "VENTRICULAR TACHYCARDIA",
        "VENTRICULAR FIBRILLATION",
        "VENTRICULAR ARRHYTHMIA",
        "VENTRICULAR EXTRASYSTOLES",
        "CARDIAC ARREST",
        "SUDDEN CARDIAC DEATH",
        "SYNCOPE",
        "BRADYCARDIA",
        "SINUS BRADYCARDIA",
    },
    "Hypersensitivity_Cutaneous": {
        "HYPERSENSITIVITY",
        "DRUG HYPERSENSITIVITY",
        "ANAPHYLACTIC REACTION",
        "ANAPHYLACTIC SHOCK",
        "ANGIOEDEMA",
        "URTICARIA",
        "RASH",
        "RASH MACULO-PAPULAR",
        "RASH PRURITIC",
        "RASH ERYTHEMATOUS",
        "RASH PAPULAR",
        "RASH GENERALISED",
        "DRUG ERUPTION",
        "PRURITUS",
        "ERYTHEMA",
        "ERYTHEMA MULTIFORME",
        "STEVENS-JOHNSON SYNDROME",
        "TOXIC EPIDERMAL NECROLYSIS",
        "DRUG REACTION WITH EOSINOPHILIA AND SYSTEMIC SYMPTOMS",
        "DERMATITIS EXFOLIATIVE",
    },
    "Neuropsychiatric_CNS_Fatigue": {
        "FATIGUE",
        "ASTHENIA",
        "SOMNOLENCE",
        "LETHARGY",
        "HEADACHE",
        "DIZZINESS",
        "SEIZURE",
        "CONFUSIONAL STATE",
        "ENCEPHALOPATHY",
        "DEPRESSION",
        "ANXIETY",
        "INSOMNIA",
        "AGITATION",
        "HALLUCINATION",
        "MENTAL STATUS CHANGES",
        "DELIRIUM",
        "TREMOR",
        "ATAXIA",
        "GAIT DISTURBANCE",
        "APHASIA",
        "HEMIPARESIS",
        "CEREBRAL OEDEMA",
    },
    "Hepatotoxicity_Transaminitis": {
        "HEPATOTOXICITY",
        "DRUG-INDUCED LIVER INJURY",
        "HEPATITIS",
        "AUTOIMMUNE HEPATITIS",
        "HEPATIC FUNCTION ABNORMAL",
        "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED",
        "TRANSAMINASES INCREASED",
        "HYPERBILIRUBINAEMIA",
        "BLOOD BILIRUBIN INCREASED",
        "LIVER INJURY",
        "HEPATIC FAILURE",
        "HEPATIC ENZYME INCREASED",
        "GAMMA-GLUTAMYLTRANSFERASE INCREASED",
        "HEPATOCELLULAR INJURY",
        "CHOLESTATIC LIVER INJURY",
        "LIVER FUNCTION TEST INCREASED",
        "LIVER FUNCTION TEST ABNORMAL",
        "BLOOD ALKALINE PHOSPHATASE INCREASED",
    },
    "Myelosuppression_Cytopenias": {
        "THROMBOCYTOPENIA",
        "PLATELET COUNT DECREASED",
        "NEUTROPENIA",
        "NEUTROPHIL COUNT DECREASED",
        "FEBRILE NEUTROPENIA",
        "ANAEMIA",
        "HAEMOGLOBIN DECREASED",
        "PANCYTOPENIA",
        "LEUKOPENIA",
        "WHITE BLOOD CELL COUNT DECREASED",
        "LYMPHOPENIA",
        "LYMPHOCYTE COUNT DECREASED",
        "MYELOSUPPRESSION",
        "BONE MARROW FAILURE",
        "CYTOPENIA",
        "APLASTIC ANAEMIA",
    },
    "Peripheral_Neuropathy_Neurotoxicity": {
        "NEUROPATHY PERIPHERAL",
        "PERIPHERAL SENSORY NEUROPATHY",
        "PERIPHERAL MOTOR NEUROPATHY",
        "POLYNEUROPATHY",
        "PARAESTHESIA",
        "HYPOAESTHESIA",
        "NEURALGIA",
        "NEUROTOXICITY",
        "DEMYELINATING POLYNEUROPATHY",
        "AUTONOMIC NEUROPATHY",
        "PERIPHERAL SENSORIMOTOR NEUROPATHY",
    },
    "Urinary_Tract_Infection_NegCtrl": {
        "URINARY TRACT INFECTION",
        "CYSTITIS",
        "PYELONEPHRITIS",
        "UROSEPSIS",
        "ESCHERICHIA URINARY TRACT INFECTION",
        "URINARY TRACT INFECTION BACTERIAL",
    },
}

# Strict ECG-QT / ventricular arrhythmia sensitivity cluster (excludes nonspecific SYNCOPE/BRADYCARDIA/SINUS BRADYCARDIA)
STRICT_QT_ECG_PTS: set[str] = {
    "ELECTROCARDIOGRAM QT PROLONGED",
    "LONG QT SYNDROME",
    "TORSADE DE POINTES",
    "VENTRICULAR TACHYCARDIA",
    "VENTRICULAR FIBRILLATION",
    "VENTRICULAR ARRHYTHMIA",
    "VENTRICULAR EXTRASYSTOLES",
    "CARDIAC ARREST",
    "SUDDEN CARDIAC DEATH",
}

CONTRASTS: list[tuple[str, list[str], list[str]]] = [
    ("DORDAVIPRONE_vs_VORASIDENIB", ["DORDAVIPRONE"], ["VORASIDENIB"]),
    ("DORDAVIPRONE_vs_TEMOZOLOMIDE", ["DORDAVIPRONE"], ["TEMOZOLOMIDE"]),
    ("DORDAVIPRONE_vs_LOMUSTINE", ["DORDAVIPRONE"], ["LOMUSTINE"]),
    ("BORTEZOMIB_vs_TEMOZOLOMIDE", ["BORTEZOMIB"], ["TEMOZOLOMIDE"]),
]

LABEL_TARGETS = [
    ("DORDAVIPRONE", "MODEYSO", "dordaviprone"),
    ("VORASIDENIB", "VORANIGO", "vorasidenib"),
    ("TEMOZOLOMIDE", "TEMODAR", "temozolomide"),
    ("LOMUSTINE", "GLEOSTINE", "lomustine"),
    ("BORTEZOMIB", "VELCADE", "bortezomib"),
]


def ensure_faers_zip(q: str) -> Path:
    dest = FAERS_DIR / f"faers_ascii_{q}.zip"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    url = f"https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"
    print(f"  Downloading {url} ...")
    with SESSION.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
        tmp.replace(dest)
    return dest


def find_zip_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    pu = prefix.upper()
    cands = [
        m for m in zf.namelist()
        if m.upper().endswith(".TXT") and Path(m).name.upper().startswith(pu)
    ]
    if not cands:
        cands = [m for m in zf.namelist() if m.upper().endswith(".TXT") and pu in m.upper()]
    return sorted(cands)[0] if cands else None


def iter_dollar_rows(zf: zipfile.ZipFile, member: str):
    with zf.open(member, "r") as raw:
        wrapper = io.TextIOWrapper(raw, encoding="latin1", errors="replace")
        hdr_line = wrapper.readline()
        if not hdr_line:
            return
        cols = [c.strip().lower() for c in hdr_line.rstrip("\r\n").split("$")]
        cidx = {c: i for i, c in enumerate(cols)}
        yield cidx
        n_cols = len(cols)
        for line in wrapper:
            parts = line.rstrip("\r\n").split("$")
            if len(parts) < n_cols:
                parts.extend([""] * (n_cols - len(parts)))
            yield parts


def match_target_drug(prod_ai: str, drugname: str) -> str | None:
    pa_u = prod_ai.upper().strip()
    dn_u = drugname.upper().strip()
    for canon, syns in DRUG_SYNONYMS.items():
        if pa_u in syns or dn_u in syns:
            return canon
        for s in syns:
            if len(s) >= 6 and (s in pa_u or s in dn_u):
                return canon
    return None


def is_glioma_cns_indication(indi_pt: str) -> bool:
    u = indi_pt.upper().strip()
    if not u:
        return False
    return any(p in u for p in GLIOMA_CNS_INDICATION_PATTERNS)


def compute_ror_fisher(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    if (a + b) == 0 or (c + d) == 0:
        return {
            "ror": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "fisher_p": 1.0,
            "haldane_applied": 0,
        }
    _, p_val = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    haldane = int(min(a, b, c, d) == 0)
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if haldane else (float(a), float(b), float(c), float(d))
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(ror) - 1.959963984540054 * se)
    hi = math.exp(math.log(ror) + 1.959963984540054 * se)
    return {
        "ror": round(ror, 3),
        "ci95_low": round(lo, 3),
        "ci95_high": round(hi, 3),
        "fisher_p": float(p_val),
        "haldane_applied": haldane,
    }


def bh_fdr(pvals: list[float]) -> list[float]:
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
        val = min(1.0, max(0.0, val))
        q[i] = val
        prev = val
    return [float(x) for x in q]


def fetch_openfda_label_safe(drug_name: str) -> dict[str, Any]:
    """Query OpenFDA drug label API with strict NOT_FOUND->0 vs RuntimeError on real API failures."""
    cp = LABEL_CACHE / f"openfda_{drug_name.lower()}.json"
    if cp.exists() and cp.stat().st_size > 0:
        return json.loads(cp.read_text(encoding="utf-8"))
    url = "https://api.fda.gov/drug/label.json"
    params = {"search": f'openfda.generic_name:"{drug_name}"', "limit": 1}
    r = SESSION.get(url, params=params, timeout=30)
    if r.status_code == 404:
        try:
            body = r.json()
        except Exception:
            body = {}
        err_code = str((body.get("error") or {}).get("code") or "")
        if err_code == "NOT_FOUND":
            out = {"results": [], "status": "NOT_FOUND"}
            cp.write_text(json.dumps(out), encoding="utf-8")
            return out
        raise RuntimeError(f"OpenFDA 404 non-NOT_FOUND error for {drug_name}: {body}")
    if r.status_code != 200:
        raise RuntimeError(f"OpenFDA HTTP {r.status_code} for {drug_name}: {r.text[:200]}")
    data = r.json()
    cp.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.25)
    return data


def fetch_dailymed_spl(brand: str, generic: str) -> tuple[str, str, str, str]:
    """Fetch official FDA DailyMed SPL XML for brand (fallback to generic), returning (setid, pub_date, title, xml_text)."""
    meta_cp = LABEL_CACHE / f"dm_meta_{generic.lower()}.json"
    xml_cp = LABEL_CACHE / f"dm_spl_{generic.lower()}.xml"
    if meta_cp.exists() and xml_cp.exists() and xml_cp.stat().st_size > 100:
        m = json.loads(meta_cp.read_text(encoding="utf-8"))
        return m["setid"], m["published_date"], m["title"], xml_cp.read_text(encoding="utf-8", errors="replace")

    chosen = None
    for qterm in (brand, generic):
        r = SESSION.get(
            "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            params={"drug_name": qterm, "pagesize": 10},
            timeout=30,
        )
        if r.status_code != 200:
            continue
        items = r.json().get("data") or []
        if not items:
            continue
        # Prefer human Rx brand match
        brand_hits = [it for it in items if brand.lower() in str(it.get("title") or "").lower()]
        chosen = brand_hits[0] if brand_hits else items[0]
        if chosen:
            break
        time.sleep(0.2)

    if not chosen:
        return "", "", "", ""

    setid = str(chosen.get("setid") or "")
    pub_date = str(chosen.get("published_date") or "")
    spl_title = str(chosen.get("title") or "")
    rx = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", timeout=40)
    rx.raise_for_status()
    xml_text = rx.text
    meta_cp.write_text(json.dumps({"setid": setid, "published_date": pub_date, "title": spl_title}, indent=2), encoding="utf-8")
    xml_cp.write_text(xml_text, encoding="utf-8")
    time.sleep(0.25)
    return setid, pub_date, spl_title, xml_text


def audit_dailymed_labels() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[3/3] Auditing live FDA DailyMed SPL XML (LOINC 34066-1 & 43685-7) across all 5 drugs...")
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    for gen, brand, qgen in LABEL_TARGETS:
        setid, pub_date, spl_title, xml_text = fetch_dailymed_spl(brand, qgen)
        boxed_text = ""
        warnings_text = ""
        subsec_records: list[tuple[str, str]] = []

        if xml_text.strip():
            root = ET.fromstring(xml_text)
            for sec in root.iter():
                if sec.tag.endswith("section"):
                    code_el = next((c for c in sec if c.tag.endswith("code")), None)
                    if code_el is not None:
                        lcode = code_el.attrib.get("code", "")
                        sec_txt = re.sub(r"\s+", " ", " ".join(t.strip() for t in sec.itertext() if t.strip())).strip()
                        if lcode == "34066-1":
                            boxed_text += " " + sec_txt
                        elif lcode == "43685-7":
                            warnings_text += " " + sec_txt
                            for comp in sec:
                                if comp.tag.endswith("component"):
                                    for sub in comp:
                                        if sub.tag.endswith("section"):
                                            t_el = next((c for c in sub if c.tag.endswith("title")), None)
                                            stitle = re.sub(r"\s+", " ", " ".join(t_el.itertext())).strip() if t_el is not None else ""
                                            sbody = re.sub(r"\s+", " ", " ".join(sub.itertext())).strip()
                                            if stitle or sbody:
                                                subsec_records.append((stitle, sbody))

        if not warnings_text.strip():
            ofda = fetch_openfda_label_safe(qgen)
            if ofda.get("results"):
                rec = ofda["results"][0]
                if not boxed_text and rec.get("boxed_warning"):
                    boxed_text = " ".join(rec["boxed_warning"])
                if not warnings_text and rec.get("warnings_and_cautions"):
                    warnings_text = " ".join(rec["warnings_and_cautions"])

        combined = (boxed_text + " " + warnings_text).lower()
        subsec_titles = [t for t, _ in subsec_records if t]
        subsec_titles_low = " | ".join(subsec_titles).lower()

        # Structured Section 5 subheader + word-bounded (\b) regexes (zero substring false positives!)
        warn_qtc = int(bool(
            re.search(r"(\bqtc\b|\bqt[\s-]+interval\b|\bqt[\s-]+prolongation\b|\btorsades?\b|\bventricular arrhythmias?\b)", subsec_titles_low)
        ))
        warn_qtc_body_mention = int(bool(
            re.search(r"(\bqtc\b|\bqt[\s-]+interval\b|\bqt[\s-]+prolongation\b|\btorsades?\b|\bventricular arrhythmias?\b)", combined)
        ))
        warn_cardiac_toxicity = int(bool(
            re.search(r"(\bcardiac toxicity\b|\bcardiotoxicity\b|\bheart failure\b)", subsec_titles_low)
            or re.search(r"(\bcongestive heart failure\b|\bdecreased left ventricular ejection fraction\b)", combined)
        ))
        warn_hypersens = int(bool(
            re.search(r"(\bhypersensitivity\b|\banaphylax\w*\b|\bsevere cutaneous\b|\bstevens-johnson\b|\btoxic epidermal necrolysis\b)", subsec_titles_low)
            or re.search(r"(\bhypersensitivity\s+reactions?\b|\banaphylactic\b|\bstevens-johnson\b|\btoxic epidermal necrolysis\b|\bangioedema\b)", combined)
        ))
        warn_hepato = int(bool(
            re.search(r"(\bhepatotoxicity\b|\bliver\b|\bhepatic\b|\btransaminas\w*\b)", subsec_titles_low)
            or re.search(r"(\bhepatotoxicity\b|\bdrug-induced liver injury\b|\bliver injury\b|\btransaminas\w*\b|\bhepatic failure\b)", combined)
        ))
        warn_myelo = int(bool(
            re.search(r"(\bmyelosuppression\b|\bthrombocytopenia\b|\bneutropenia\b|\bcytopenia\w*\b|\bhematologic\b|\baplastic\b)", subsec_titles_low)
            or re.search(r"(\bmyelosuppression\b|\bthrombocytopenia\b|\bneutropenia\b|\bpancytopenia\b|\baplastic anemia\b|\bbone marrow suppression\b)", combined)
        ))
        warn_neuropathy = int(bool(
            re.search(r"(\bperipheral neuropathy\b|\bneuropathy\b)", subsec_titles_low)
            or re.search(r"(\bperipheral\s+(?:sensory\s+|motor\s+)?neuropathy\b|\bpolyneuropathy\b)", combined)
        ))
        warn_cns_neuro = int(bool(
            re.search(r"(\bposterior reversible\b|\bencephalopathy\b|\bseizures?\b|\bcns\b|\bneurologic\b|\bpsychiatric\b)", subsec_titles_low)
            or re.search(r"(\bposterior reversible encephalopathy\b|\bpres\b|\bencephalopathy\b|\bseizures?\b)", combined)
        ))
        warn_embryo = int(bool(re.search(r"(\bembryo-fetal\b|\bembryofetal\b|\bteratogen\w*\b)", combined)))

        sec53_cardiac_excerpt = ""
        for stitle, sbody in subsec_records:
            if re.search(r"\bcardiac toxicity\b", stitle.lower()):
                sec53_cardiac_excerpt = sbody[:500]
                break

        row = {
            "drug": gen,
            "brand": brand,
            "dailymed_setid": setid,
            "dailymed_spl_published_date": pub_date,
            "has_boxed_warning": int(len(boxed_text.strip()) > 20),
            "warn_qtc_arrhythmia": warn_qtc,
            "warn_qtc_body_mention": warn_qtc_body_mention,
            "warn_cardiac_toxicity": warn_cardiac_toxicity,
            "warn_hypersensitivity": warn_hypersens,
            "warn_hepatotoxicity": warn_hepato,
            "warn_myelosuppression": warn_myelo,
            "warn_peripheral_neuropathy": warn_neuropathy,
            "warn_cns_encephalopathy": warn_cns_neuro,
            "warn_embryofetal": warn_embryo,
            "n_section5_subsections": len(subsec_titles),
        }
        rows.append(row)
        details[gen] = {
            "brand": brand,
            "setid": setid,
            "spl_published_revision_date": pub_date,
            "spl_title": spl_title[:160],
            "has_boxed_warning": bool(row["has_boxed_warning"]),
            "boxed_excerpt": boxed_text.strip()[:400],
            "section5_subheaders": subsec_titles,
            "warn_qtc_dedicated_sec5": bool(warn_qtc),
            "warn_qtc_body_mention": bool(warn_qtc_body_mention),
            "warn_cardiac_toxicity_sec5": bool(warn_cardiac_toxicity),
            "sec53_cardiac_excerpt": sec53_cardiac_excerpt,
        }
        print(
            f"  {gen:13s} ({brand:9s}, {pub_date}): Boxed={row['has_boxed_warning']} | "
            f"QTc_Sec5={warn_qtc} (BodyQT={warn_qtc_body_mention}, CardiacSec5={warn_cardiac_toxicity}) | "
            f"Hypersens={warn_hypersens} | Hepato={warn_hepato} | "
            f"Myelo={warn_myelo} | PeriphNeuro={warn_neuropathy} | Sec5={subsec_titles[:6]}"
        )

    return pd.DataFrame(rows), details


def main() -> None:
    print("[1/3] Parsing 8 official FDA CDER FAERS ASCII quarters (2024Q4-2026Q3)...")
    zips = {q: ensure_faers_zip(q) for q in QUARTERS}

    # Pass 1: Global DEMO deduplication across all 8 quarters + DELETED purge
    best_case: dict[str, tuple[int, int, int, str, str]] = {}
    first_seen_q: dict[str, str] = {}
    deleted_caseids: set[str] = set()
    raw_demo_rows = 0

    for q in QUARTERS:
        with zipfile.ZipFile(zips[q], "r") as zf:
            del_mem = find_zip_member(zf, "DELETE")
            if del_mem:
                with zf.open(del_mem, "r") as raw:
                    for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
                        cid = line.strip()
                        if cid and cid.isdigit():
                            deleted_caseids.add(cid)
            demo_mem = find_zip_member(zf, "DEMO")
            assert demo_mem is not None, f"Missing DEMO in {q}"
            it = iter_dollar_rows(zf, demo_mem)
            cidx = next(it)
            i_pid = cidx["primaryid"]
            i_cid = cidx["caseid"]
            i_ver = cidx["caseversion"]
            i_dt = cidx["fda_dt"]
            for parts in it:
                raw_demo_rows += 1
                pid_s = parts[i_pid].strip()
                cid_s = parts[i_cid].strip()
                if not pid_s or not cid_s:
                    continue
                try:
                    ver_i = int(parts[i_ver].strip() or "0")
                except ValueError:
                    ver_i = 0
                try:
                    dt_i = int(parts[i_dt].strip() or "0")
                except ValueError:
                    dt_i = 0
                try:
                    pid_i = int(pid_s)
                except ValueError:
                    pid_i = 0
                key = (ver_i, dt_i, pid_i)
                if cid_s not in first_seen_q:
                    first_seen_q[cid_s] = q
                prev = best_case.get(cid_s)
                if prev is None or key > prev[:3]:
                    best_case[cid_s] = (ver_i, dt_i, pid_i, pid_s, q)

    n_unique_pre_del = len(best_case)
    deleted_in_window = deleted_caseids & set(best_case.keys())
    active_pid_to_quarter: dict[str, str] = {}
    active_pid_to_first_q: dict[str, str] = {}
    active_pid_to_caseid: dict[str, tuple[str, int]] = {}
    for cid, rec in best_case.items():
        if cid not in deleted_in_window:
            active_pid_to_quarter[rec[3]] = rec[4]
            active_pid_to_first_q[rec[3]] = first_seen_q[cid]
            active_pid_to_caseid[rec[3]] = (cid, rec[0])
    n_final_cases = len(active_pid_to_quarter)
    print(
        f"  DEMO raw={raw_demo_rows:,} -> unique caseids={n_unique_pre_del:,} "
        f"-> deleted list={len(deleted_caseids):,} (in-window={len(deleted_in_window):,}) "
        f"-> final deduplicated cases={n_final_cases:,}"
    )

    # Pass 2: Extract PS hits for our 5 drugs + investigational ClpP token mentions
    ps_hits: dict[str, tuple[str, set[str]]] = {}
    inv_clpp_ps: Counter[str] = Counter()

    for q in QUARTERS:
        with zipfile.ZipFile(zips[q], "r") as zf:
            drug_mem = find_zip_member(zf, "DRUG")
            assert drug_mem is not None
            it = iter_dollar_rows(zf, drug_mem)
            cidx = next(it)
            i_pid = cidx["primaryid"]
            i_dseq = cidx["drug_seq"]
            i_role = cidx["role_cod"]
            i_dn = cidx["drugname"]
            i_pai = cidx.get("prod_ai", -1)
            for parts in it:
                if parts[i_role].strip().upper() != "PS":
                    continue
                pid = parts[i_pid].strip()
                if active_pid_to_quarter.get(pid) != q:
                    continue
                dn = parts[i_dn].strip()
                pai = parts[i_pai].strip() if i_pai >= 0 else ""
                canon = match_target_drug(pai, dn)
                if canon:
                    dseq = parts[i_dseq].strip()
                    if pid not in ps_hits:
                        ps_hits[pid] = (canon, {dseq})
                    elif ps_hits[pid][0] == canon:
                        ps_hits[pid][1].add(dseq)
                else:
                    ub = f"{pai.upper()} {dn.upper()}"
                    for tok in INVESTIGATIONAL_CLPP_TOKENS:
                        if tok in ub:
                            inv_clpp_ps[tok] += 1
                            break

    # Pass 3: Extract PS-linked Glioma_CNS_Tumor_Only indications, REAC preferred terms, strict QT sensitivity, & case-level confounding
    glioma_pids: set[str] = set()
    pid_clusters: dict[str, set[str]] = defaultdict(set)
    pid_strict_qt: set[str] = set()
    pid_all_pts: dict[str, list[str]] = defaultdict(list)
    pid_concomitant_drugs: dict[str, list[str]] = defaultdict(list)
    drug_top_pts: dict[str, Counter[str]] = {d: Counter() for d in DRUG_SYNONYMS}
    drug_top_indis: dict[str, Counter[str]] = {d: Counter() for d in DRUG_SYNONYMS}
    dord_qtc_pts: Counter[str] = Counter()
    dord_hyp_pts: Counter[str] = Counter()

    pt_to_cluster: dict[str, list[str]] = defaultdict(list)
    for cname, pts in AE_CLUSTERS.items():
        for pt in pts:
            pt_to_cluster[pt].append(cname)

    dord_pids_all_q = {pid for pid, (canon, _) in ps_hits.items() if canon == "DORDAVIPRONE"}

    for q in QUARTERS:
        q_pids = {pid for pid in ps_hits if active_pid_to_quarter[pid] == q}
        if not q_pids:
            continue
        q_dord_pids = q_pids & dord_pids_all_q
        with zipfile.ZipFile(zips[q], "r") as zf:
            if q_dord_pids:
                drug_mem = find_zip_member(zf, "DRUG")
                if drug_mem:
                    it = iter_dollar_rows(zf, drug_mem)
                    cidx = next(it)
                    i_pid = cidx["primaryid"]
                    i_role = cidx["role_cod"]
                    i_dn = cidx["drugname"]
                    i_pai = cidx.get("prod_ai", -1)
                    for parts in it:
                        pid = parts[i_pid].strip()
                        if pid not in q_dord_pids:
                            continue
                        role = parts[i_role].strip().upper()
                        if role != "PS":
                            label_d = (parts[i_pai].strip() if i_pai >= 0 and parts[i_pai].strip() else parts[i_dn].strip()).upper()
                            if label_d and label_d not in pid_concomitant_drugs[pid]:
                                pid_concomitant_drugs[pid].append(label_d)
            indi_mem = find_zip_member(zf, "INDI")
            if indi_mem:
                it = iter_dollar_rows(zf, indi_mem)
                cidx = next(it)
                i_pid = cidx["primaryid"]
                i_dseq = cidx["indi_drug_seq"]
                i_pt = cidx["indi_pt"]
                for parts in it:
                    pid = parts[i_pid].strip()
                    if pid not in q_pids:
                        continue
                    if parts[i_dseq].strip() in ps_hits[pid][1]:
                        ipt = parts[i_pt].strip().upper()
                        if ipt:
                            drug_top_indis[ps_hits[pid][0]][ipt] += 1
                        if is_glioma_cns_indication(ipt):
                            glioma_pids.add(pid)
            reac_mem = find_zip_member(zf, "REAC")
            assert reac_mem is not None
            it = iter_dollar_rows(zf, reac_mem)
            cidx = next(it)
            i_pid = cidx["primaryid"]
            i_pt = cidx["pt"]
            seen_pid_pt: set[tuple[str, str]] = set()
            for parts in it:
                pid = parts[i_pid].strip()
                if pid not in q_pids:
                    continue
                pt_u = parts[i_pt].strip().upper()
                if not pt_u or (pid, pt_u) in seen_pid_pt:
                    continue
                seen_pid_pt.add((pid, pt_u))
                canon = ps_hits[pid][0]
                drug_top_pts[canon][pt_u] += 1
                if canon == "DORDAVIPRONE":
                    pid_all_pts[pid].append(pt_u)
                if pt_u in STRICT_QT_ECG_PTS:
                    pid_strict_qt.add(pid)
                if pt_u in pt_to_cluster:
                    for cn in pt_to_cluster[pt_u]:
                        pid_clusters[pid].add(cn)
                        if canon == "DORDAVIPRONE" and cn == "QTc_Arrhythmia_Syncope":
                            dord_qtc_pts[pt_u] += 1
                        if canon == "DORDAVIPRONE" and cn == "Hypersensitivity_Cutaneous":
                            dord_hyp_pts[pt_u] += 1

    print("[2/3] Computing active-comparator disproportionality (49 testable tests across 3 separate BH-FDR families + strict ECG-QT sensitivity)...")
    drug_pids_all: dict[str, set[str]] = defaultdict(set)
    drug_pids_gli: dict[str, set[str]] = defaultdict(set)
    quarterly_ps: dict[str, dict[str, int]] = {d: {q: 0 for q in QUARTERS} for d in DRUG_SYNONYMS}
    quarterly_first: dict[str, dict[str, int]] = {d: {q: 0 for q in QUARTERS} for d in DRUG_SYNONYMS}

    for pid, (canon, _) in ps_hits.items():
        drug_pids_all[canon].add(pid)
        quarterly_ps[canon][active_pid_to_quarter[pid]] += 1
        quarterly_first[canon][active_pid_to_first_q[pid]] += 1
        if pid in glioma_pids:
            drug_pids_gli[canon].add(pid)

    # Case-level audit of broad QTc / Arrhythmia & Syncope reports in Dordaviprone
    dord_broad_cardiac_cases: list[dict[str, Any]] = []
    for pid in sorted(drug_pids_all["DORDAVIPRONE"]):
        if "QTc_Arrhythmia_Syncope" in pid_clusters[pid]:
            cid, cver = active_pid_to_caseid[pid]
            dord_broad_cardiac_cases.append({
                "caseid": cid,
                "caseversion": cver,
                "primaryid": pid,
                "quarter": active_pid_to_quarter[pid],
                "in_glioma_cns_stratum": pid in glioma_pids,
                "strict_ecg_qt_match": pid in pid_strict_qt,
                "all_reported_pts": sorted(pid_all_pts[pid]),
                "concomitant_drugs": sorted(pid_concomitant_drugs[pid]),
            })

    # Pre-specified BH-FDR family assignment (excluding degenerate N=0 Bortezomib-Glioma rows!)
    def assign_fdr_family(stratum: str, contrast: str, n_tgt: int, n_cmp: int) -> str:
        if n_tgt == 0 or n_cmp == 0:
            return "Excluded_N0"
        if contrast.startswith("DORDAVIPRONE") and stratum == "Glioma_CNS_Tumor_Only":
            return "Dordaviprone_Glioma_CNS"
        if contrast.startswith("DORDAVIPRONE") and stratum == "All_Indications":
            return "Dordaviprone_All_Indications"
        return "Bortezomib_PositiveControl_All"

    res_rows: list[dict[str, Any]] = []
    for stratum, pool_map in [("All_Indications", drug_pids_all), ("Glioma_CNS_Tumor_Only", drug_pids_gli)]:
        for cname_contrast, target_drugs, comp_drugs in CONTRASTS:
            tgt_set: set[str] = set()
            for td in target_drugs:
                tgt_set |= pool_map[td]
            cmp_set: set[str] = set()
            for cd in comp_drugs:
                cmp_set |= pool_map[cd]
            n_tgt = len(tgt_set)
            n_cmp = len(cmp_set)
            fam = assign_fdr_family(stratum, cname_contrast, n_tgt, n_cmp)
            testable = int(fam != "Excluded_N0")
            for cl_name in AE_CLUSTERS:
                a = sum(1 for pid in tgt_set if cl_name in pid_clusters[pid])
                b = n_tgt - a
                c = sum(1 for pid in cmp_set if cl_name in pid_clusters[pid])
                d = n_cmp - c
                st = compute_ror_fisher(a, b, c, d)
                res_rows.append({
                    "stratum": stratum,
                    "contrast": cname_contrast,
                    "fdr_family": fam,
                    "testable": testable,
                    "target_group": "+".join(target_drugs),
                    "comparator_group": "+".join(comp_drugs),
                    "ae_cluster": cl_name,
                    "is_negative_control": int(cl_name.endswith("NegCtrl")),
                    "target_events_a": a,
                    "target_total": n_tgt,
                    "target_pct": round(100.0 * a / n_tgt, 2) if n_tgt else 0.0,
                    "comp_events_c": c,
                    "comp_total": n_cmp,
                    "comp_pct": round(100.0 * c / n_cmp, 2) if n_cmp else 0.0,
                    "ror": "" if math.isnan(st["ror"]) else st["ror"],
                    "ci95_low": "" if math.isnan(st["ci95_low"]) else st["ci95_low"],
                    "ci95_high": "" if math.isnan(st["ci95_high"]) else st["ci95_high"],
                    "fisher_p": "" if not testable else st["fisher_p"],
                    "haldane_applied": st["haldane_applied"],
                })

    df_res = pd.DataFrame(res_rows)

    # Compute separate pre-specified family BH-FDR q-values (NEVER pooling Bortezomib positive controls with Dordaviprone, and excluding N=0 rows!)
    fam_m_col = np.zeros(len(df_res), dtype=int)
    q_fam_col: list[Any] = [""] * len(df_res)
    for fam_name in ("Dordaviprone_Glioma_CNS", "Dordaviprone_All_Indications", "Bortezomib_PositiveControl_All"):
        idx = df_res.index[df_res["fdr_family"] == fam_name].tolist()
        pvals_f = [float(df_res.loc[i_row, "fisher_p"]) for i_row in idx]
        qs = bh_fdr(pvals_f)
        for i_row, qv in zip(idx, qs):
            fam_m_col[i_row] = len(idx)
            q_fam_col[i_row] = qv
    df_res["fdr_family_m"] = fam_m_col
    df_res["fdr_q_family"] = q_fam_col

    # Also compute strict ECG-QT-specific sensitivity analysis across all testable contrasts
    strict_qt_sensitivity: list[dict[str, Any]] = []
    for stratum, pool_map in [("Glioma_CNS_Tumor_Only", drug_pids_gli), ("All_Indications", drug_pids_all)]:
        for cname_contrast, target_drugs, comp_drugs in CONTRASTS:
            tgt_set = set().union(*(pool_map[td] for td in target_drugs))
            cmp_set = set().union(*(pool_map[cd] for cd in comp_drugs))
            n_tgt, n_cmp = len(tgt_set), len(cmp_set)
            if n_tgt == 0 or n_cmp == 0:
                continue
            a = sum(1 for pid in tgt_set if pid in pid_strict_qt)
            b = n_tgt - a
            c = sum(1 for pid in cmp_set if pid in pid_strict_qt)
            d = n_cmp - c
            st = compute_ror_fisher(a, b, c, d)
            strict_qt_sensitivity.append({
                "stratum": stratum,
                "contrast": cname_contrast,
                "target_strict_qt_a": a,
                "target_total": n_tgt,
                "target_pct": round(100.0 * a / n_tgt, 2),
                "comp_strict_qt_c": c,
                "comp_total": n_cmp,
                "comp_pct": round(100.0 * c / n_cmp, 2),
                "ror": st["ror"],
                "ci95_low": st["ci95_low"],
                "ci95_high": st["ci95_high"],
                "fisher_p": st["fisher_p"],
                "haldane_applied": st["haldane_applied"],
            })

    # Print key cohorts & significant contrasts
    drug_summary = {}
    for d in DRUG_SYNONYMS:
        sa = drug_pids_all[d]
        sg = drug_pids_gli[d]
        drug_summary[d] = {
            "ps_all_indications": len(sa),
            "ps_glioma_cns_only": len(sg),
            "glioma_cns_share_pct": round(100.0 * len(sg) / len(sa), 1) if sa else 0.0,
            "quarterly_ps": quarterly_ps[d],
            "quarterly_ps_first_seen": quarterly_first[d],
            "cluster_counts_all": {cl: sum(1 for p in sa if cl in pid_clusters[p]) for cl in AE_CLUSTERS},
            "cluster_counts_glioma": {cl: sum(1 for p in sg if cl in pid_clusters[p]) for cl in AE_CLUSTERS},
            "strict_ecg_qt_all": sum(1 for p in sa if p in pid_strict_qt),
            "strict_ecg_qt_glioma": sum(1 for p in sg if p in pid_strict_qt),
            "top_10_pts": drug_top_pts[d].most_common(10),
            "top_5_indications": drug_top_indis[d].most_common(5),
        }
        print(
            f"  {d:13s}: PS_All={len(sa):5d} | PS_GliomaCNS={len(sg):4d} ({drug_summary[d]['glioma_cns_share_pct']:5.1f}%) | "
            f"QTcBroad={drug_summary[d]['cluster_counts_all']['QTc_Arrhythmia_Syncope']:3d} (StrictQT={drug_summary[d]['strict_ecg_qt_all']:2d}) | "
            f"Hyp={drug_summary[d]['cluster_counts_all']['Hypersensitivity_Cutaneous']:3d} | "
            f"CNS={drug_summary[d]['cluster_counts_all']['Neuropsychiatric_CNS_Fatigue']:3d} | "
            f"Hep={drug_summary[d]['cluster_counts_all']['Hepatotoxicity_Transaminitis']:3d} | "
            f"Myel={drug_summary[d]['cluster_counts_all']['Myelosuppression_Cytopenias']:4d} | "
            f"PN={drug_summary[d]['cluster_counts_all']['Peripheral_Neuropathy_Neurotoxicity']:3d} | "
            f"UTI={drug_summary[d]['cluster_counts_all']['Urinary_Tract_Infection_NegCtrl']:3d}"
        )

    print("\n  Key family-FDR-significant (fdr_q_family < 0.05) or notable testable contrasts:")
    testable_df = df_res[df_res["testable"] == 1]
    for _, r in testable_df.iterrows():
        qf = float(r["fdr_q_family"])
        pf = float(r["fisher_p"])
        if qf < 0.05 or (r["contrast"].startswith("DORDAVIPRONE") and r["ae_cluster"] in ("QTc_Arrhythmia_Syncope", "Urinary_Tract_Infection_NegCtrl")):
            print(
                f"    [{r['fdr_family']:30s} m={r['fdr_family_m']:2d}] {r['contrast']:28s} | {r['ae_cluster']:35s} | "
                f"{r['target_events_a']}/{r['target_total']} ({r['target_pct']}%) vs {r['comp_events_c']}/{r['comp_total']} ({r['comp_pct']}%) | "
                f"ROR={r['ror']} ({r['ci95_low']}-{r['ci95_high']}) p={pf:.3g} q_fam={qf:.3g}"
            )

    df_lbl, lbl_details = audit_dailymed_labels()

    df_res.to_csv(ROOT / "faers_clpp_context_results.csv", index=False)
    df_lbl.to_csv(ROOT / "faers_clpp_label_audit.csv", index=False)

    family_summary = {}
    for fam_name in ("Dordaviprone_Glioma_CNS", "Dordaviprone_All_Indications", "Bortezomib_PositiveControl_All"):
        sub = testable_df[testable_df["fdr_family"] == fam_name]
        family_summary[fam_name] = {
            "m_tests": int(len(sub)),
            "n_fdr_sig_q05": int(sum(float(x) < 0.05 for x in sub["fdr_q_family"])),
            "neg_ctrl_uti_fdr_sig": int(sum(float(r["fdr_q_family"]) < 0.05 for _, r in sub.iterrows() if r["is_negative_control"] == 1)),
        }

    audit_json = {
        "quarters": QUARTERS,
        "demo_dedup_audit": {
            "raw_demo_rows": raw_demo_rows,
            "unique_caseids_pre_delete": n_unique_pre_del,
            "fda_deleted_total_list": len(deleted_caseids),
            "fda_deleted_in_window": len(deleted_in_window),
            "final_deduplicated_cases": n_final_cases,
        },
        "investigational_clpp_ps_mentions": dict(inv_clpp_ps),
        "dordaviprone_qtc_broad_pt_breakdown": dict(dord_qtc_pts.most_common()),
        "dordaviprone_strict_ecg_qt_counts": {
            "glioma_cns": f"{drug_summary['DORDAVIPRONE']['strict_ecg_qt_glioma']}/{drug_summary['DORDAVIPRONE']['ps_glioma_cns_only']}",
            "all_indications": f"{drug_summary['DORDAVIPRONE']['strict_ecg_qt_all']}/{drug_summary['DORDAVIPRONE']['ps_all_indications']}",
        },
        "dordaviprone_broad_cardiac_cases": dord_broad_cardiac_cases,
        "modeyso_fda_spl_qtc_trial_rates": {
            "sec52_qtc_increase_gt_60ms_pct": 6.0,
            "sec52_qtc_gt_500ms_pct": 1.2,
            "sec52_post_baseline_ecg_n": 82,
            "sec122_mean_delta_qtcf_ms": 11.8,
            "sec122_delta_qtcf_90ci_ms": [9.8, 13.7],
        },
        "strict_ecg_qt_sensitivity": strict_qt_sensitivity,
        "dordaviprone_hypersensitivity_pt_breakdown": dict(dord_hyp_pts.most_common()),
        "drug_summary": drug_summary,
        "n_rows_total_grid": len(df_res),
        "n_excluded_n0_bortezomib_glioma": int((df_res["testable"] == 0).sum()),
        "n_testable_tests": int(len(testable_df)),
        "fdr_family_summary": family_summary,
        "n_fdr_sig_across_3_families": int(sum(float(x) < 0.05 for x in testable_df["fdr_q_family"])),
        "negative_control_uti_fdr_sig_count": int(sum(float(r["fdr_q_family"]) < 0.05 for _, r in testable_df.iterrows() if r["is_negative_control"] == 1)),
        "dailymed_label_details": lbl_details,
    }
    (ROOT / "faers_clpp_audit.json").write_text(json.dumps(audit_json, indent=2), encoding="utf-8")
    print("\n[DONE] Wrote faers_clpp_context_results.csv, faers_clpp_label_audit.csv, faers_clpp_audit.json")


if __name__ == "__main__":
    main()
