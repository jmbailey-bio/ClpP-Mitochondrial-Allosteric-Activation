#!/usr/bin/env python3
"""Live ClinicalTrials.gov v2 ClpP Modulator Pipeline & Open Targets Platform v4
Mitochondrial Proteostasis / Imipridone Axis Genetic Constraint Audit.

Portable, zero-hardcoded-path script querying:
  1. ClinicalTrials.gov API v2 across ONC201/dordaviprone/TIC10/Modeyso, ONC206,
     ONC212, TR-107, and generic "ClpP" interventional trials, deduplicated by NCT ID,
     audited by Phase, Status, Enrollment (Actual vs Anticipated), Indication
     (H3 K27M DMG / Glioma, AML / Hematologic, Solid / Neuroendocrine, Other),
     Monotherapy vs Combination (strict experimental armGroup parsing), and
     Pediatric / Adult eligibility.
  2. Open Targets Platform v4 GraphQL for gnomAD genetic constraint (LOF o/e, LOEUF,
     pLI, missense o/e, missense Z), small-molecule tractability, and target safety
     liabilities across the 10-gene mitochondrial proteostasis & imipridone pharmacology
     axis: CLPP, CLPX, LONP1, HSPD1, HSPE1, SDHA, SDHB, TUFM, DRD2, DRD3.

Outputs:
  - clpp_clinical_trials.csv
  - clpp_clinical_trials_summary.json
  - clpp_opentargets_constraint.csv
  - clpp_opentargets_summary.json

Run via:
  uv run --python 3.12 --with numpy --with scipy --with pandas --with requests clinical_genetics_clpp_audit.py
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "clinical_ot"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ClpP-Mitochondrial-Allosteric-Activation/1.0 (academic-research)"})

CT_API = "https://clinicaltrials.gov/api/v2/studies"
OT_API = "https://api.platform.opentargets.org/api/v4/graphql"

# Canonical clinical ClpP modulator synonyms -> standardized agent name
CLPP_AGENTS: dict[str, list[str]] = {
    "ONC201 (dordaviprone)": ["ONC201", "ONC-201", "dordaviprone", "TIC10", "TIC-10", "Modeyso"],
    "ONC206": ["ONC206", "ONC-206", "JZP3507"],
    "ONC212": ["ONC212", "ONC-212"],
    "TR-107": ["TR-107", "TR107"],
}

PARTNER_PATTERNS: list[tuple[str, list[str]]] = [
    ("Radiotherapy", ["radiation", "radiotherapy", "imrt", "proton", "re-irradiation", "reirradiation"]),
    ("PI3K_mTOR_Paxalisib", ["paxalisib", "gdc-0084", "everolimus", "temsirolimus", "sirolimus", "alpelisib"]),
    ("HDAC_Epigenetic", ["panobinostat", "vorinostat", "entinostat", "azacitidine", "decitabine"]),
    ("Temozolomide_Alkylator", ["temozolomide", "lomustine", "carmustine", "cyclophosphamide", "carboplatin", "cisplatin"]),
    ("ICI_PD1_PDL1", ["nivolumab", "pembrolizumab", "atezolizumab", "durvalumab", "ipilimumab", "cemiplimab"]),
    ("Heme_Venetoclax_Chemo", ["venetoclax", "cytarabine", "bortezomib", "dexamethasone", "ixazomib", "lenalidomide"]),
    ("Chemotherapy_Cytotoxic", ["paclitaxel", "docetaxel", "doxorubicin", "topotecan", "irinotecan", "etoposide", "methotrexate"]),
    ("Kinase_Targeted", ["bevacizumab", "trametinib", "dabrafenib", "erlotinib", "lapatinib", "imatinib", "sunitinib", "ribociclib", "palbociclib", "olaparib", "niraparib", "fulvestrant"]),
]

PROBE_DRUG_TOKENS = (
    "placebo", "midazolam", "rabeprazole", "itraconazole", "rifampin", "omeprazole",
    "food", "high-fat", "rosuvastatin", "digoxin", "caffeine", "famotidine", "ketoconazole",
    "biopsy", "imaging", "mri", "pet", "questionnaire", "quality of life", "blood", "pharmacokinetic",
)

ACTIVE_STATUSES = {"RECRUITING", "ACTIVE_NOT_RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"}
DISCONTINUED_STATUSES = {"TERMINATED", "WITHDRAWN", "SUSPENDED"}

AXIS_GENES = ["CLPP", "CLPX", "LONP1", "HSPD1", "HSPE1", "SDHA", "SDHB", "TUFM", "DRD2", "DRD3"]
GENE_ROLES = {
    "CLPP": "Mitochondrial_ClpP_Peptidase",
    "CLPX": "Endogenous_ClpX_Unfoldase",
    "LONP1": "Parallel_Matrix_Protease",
    "HSPD1": "Mitochondrial_HSP60_Chaperonin",
    "HSPE1": "Mitochondrial_HSP10_Cochaperonin",
    "SDHA": "OXPHOS_Complex_II_Substrate",
    "SDHB": "OXPHOS_Complex_II_Substrate",
    "TUFM": "Mitochondrial_Elongation_Factor_Substrate",
    "DRD2": "Imipridone_GPCR_OffTarget",
    "DRD3": "Imipridone_GPCR_OffTarget",
}


def fetch_json_cached(
    url: str,
    params: dict[str, Any] | None,
    cache_name: str,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cp = CACHE_DIR / cache_name
    if cp.exists() and cp.stat().st_size > 0:
        return json.loads(cp.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            if method == "POST":
                r = SESSION.post(url, json=json_body, timeout=40)
            else:
                r = SESSION.get(url, params=params, timeout=40)
            r.raise_for_status()
            data = r.json()
            cp.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.15)
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed request to {url}")


def query_ctgov_term(term: str, field: str = "query.intr") -> list[dict[str, Any]]:
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", f"ct_{field}_{term}") + ".json"
    cp = CACHE_DIR / safe_name
    if cp.exists() and cp.stat().st_size > 0:
        return json.loads(cp.read_text(encoding="utf-8"))
    studies: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {field: term, "pageSize": 100}
        if page_token:
            params["pageToken"] = page_token
        r = SESSION.get(CT_API, params=params, timeout=40)
        r.raise_for_status()
        payload = r.json()
        studies.extend(payload.get("studies") or [])
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
        time.sleep(0.15)
    cp.write_text(json.dumps(studies), encoding="utf-8")
    return studies


def match_clpp_agents_in_text(text: str) -> list[str]:
    found: list[str] = []
    t_low = text.lower()
    for canon, syns in CLPP_AGENTS.items():
        for s in syns:
            if re.search(rf"(?<![a-z0-9]){re.escape(s.lower())}(?![a-z0-9])", t_low):
                found.append(canon)
                break
    return found


def classify_indication(conds: list[str], title: str) -> str:
    txt = (" ".join(conds) + " " + title).lower()
    if any(k in txt for k in ("healthy", "pharmacokinetic", "bioequivalence", "food effect", "drug-drug interaction")) and not re.search(
        r"((?<!para)\bglioma\b|leukemia|myeloma|cancer|carcinoma|tumou?r|lymphoma|\bdipg\b|\bdmg\b)", txt
    ):
        return "Healthy_PK_Other"
    # Check pheochromocytoma / paraganglioma BEFORE glioma so "paraganglioma" never falsely matches "glioma"
    if re.search(r"(\bpheochromocytoma\b|\bparaganglioma\b|\bpcpg\b|\bpc-pg\b)", txt):
        return "Solid_Neuroendocrine"
    if re.search(
        r"(h3\s*k27m|diffuse midline glioma|\bdipg\b|\bdmg\b|diffuse intrinsic pontine|glioblastoma|(?<!para)\bglioma\b|astrocytoma|ependymoma|medulloblastoma|meningioma|cns tumou?r|brain tumou?r|brain neoplasm|central nervous system neoplasm)",
        txt,
    ):
        return "H3K27M_DMG_Glioma_CNS"
    if re.search(r"(leuk[ae]mia|\baml\b|\bmyeloma\b|\blymphoma\b|\bmds\b|myelodysplastic|h[ae]matologic)", txt):
        return "AML_Hematologic"
    if re.search(r"(neuroendocrine|endometrial|breast|prostate|colorectal|ovarian|solid tumou?r|carcinoma|sarcoma|melanoma|neoplasm|cancer|advanced malignancies|refractory malignancies)", txt):
        return "Solid_Neuroendocrine"
    return "Other_NonOncology"


def parse_age_years(age_str: str | None) -> float | None:
    if not age_str:
        return None
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(Year|Month|Week|Day)", age_str, re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("year"):
        return val
    if unit.startswith("month"):
        return val / 12.0
    if unit.startswith("week"):
        return val / 52.0
    if unit.startswith("day"):
        return val / 365.25
    return None


def is_probe_or_non_partner(iv_name: str) -> bool:
    low = iv_name.lower().strip()
    if not low or len(low) < 2:
        return True
    if any(tok in low for tok in PROBE_DRUG_TOKENS):
        return True
    if re.match(r"^(?:phase\s*[i12v]+|dose\s+(?:escalation|expansion)|standard\s+of\s+care\s+monitoring|observation|supportive\s+care)", low):
        return True
    return False


def run_ctgov_audit() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[1/2] Querying live ClinicalTrials.gov API v2 across ClpP modulator programs...")
    raw_by_nct: dict[str, dict[str, Any]] = {}
    search_terms = [
        ("query.intr", "ONC201"),
        ("query.intr", "dordaviprone"),
        ("query.intr", "TIC10"),
        ("query.intr", "Modeyso"),
        ("query.intr", "ONC206"),
        ("query.intr", "JZP3507"),
        ("query.intr", "ONC212"),
        ("query.intr", "TR-107"),
        ("query.term", "ONC201 OR dordaviprone OR ONC206 OR ONC212"),
        ("query.term", "\"ClpP\" AND (activator OR agonist OR imipridone OR ONC201 OR ONC206 OR TR-107)"),
    ]
    for field, term in search_terms:
        for st in query_ctgov_term(term, field=field):
            nct = (st.get("protocolSection", {}).get("identificationModule", {}) or {}).get("nctId")
            if nct:
                raw_by_nct[nct] = st

    rows: list[dict[str, Any]] = []
    excluded_non_clpp = 0
    excluded_expanded_access: list[dict[str, str]] = []

    for nct, st in sorted(raw_by_nct.items()):
        ps = st.get("protocolSection") or {}
        idm = ps.get("identificationModule") or {}
        stm = ps.get("statusModule") or {}
        dsm = ps.get("designModule") or {}
        cndm = ps.get("conditionsModule") or {}
        aim = ps.get("armsInterventionsModule") or {}
        elm = ps.get("eligibilityModule") or {}
        spm = ps.get("sponsorCollaboratorsModule") or {}

        study_type = str(dsm.get("studyType") or "")
        if study_type.upper() != "INTERVENTIONAL":
            excluded_non_clpp += 1
            if study_type.upper() == "EXPANDED_ACCESS":
                excluded_expanded_access.append({
                    "nct_id": nct,
                    "study_type": study_type,
                    "brief_title": str(idm.get("briefTitle") or ""),
                })
            continue

        title = str(idm.get("briefTitle") or "")
        official_title = str(idm.get("officialTitle") or "")
        interventions = aim.get("interventions") or []
        arm_groups = aim.get("armGroups") or []

        # Collect intervention names and aliases strictly to confirm an actual ClpP agent is administered
        iv_names_all: list[str] = []
        iv_by_label: dict[str, list[dict[str, Any]]] = {}
        clpp_iv_names: set[str] = set()
        agents_in_ivs: list[str] = []

        for iv in interventions:
            nm = str(iv.get("name") or "")
            desc = str(iv.get("description") or "")
            others = [str(x) for x in (iv.get("otherNames") or [])]
            iv_type = str(iv.get("type") or "").upper()
            full_iv_str = " ".join([nm, desc] + others)
            name_and_others = " ".join([nm] + others)
            iv_names_all.append(nm)
            matched = match_clpp_agents_in_text(full_iv_str)
            if matched:
                clpp_iv_names.add(nm)
                for ag in matched:
                    if ag not in agents_in_ivs:
                        agents_in_ivs.append(ag)
            for lbl in (iv.get("armGroupLabels") or []):
                iv_by_label.setdefault(lbl, []).append({
                    "name": nm,
                    "type": iv_type,
                    "name_others": name_and_others,
                    "full": full_iv_str,
                    "is_clpp": bool(matched),
                })

        if not agents_in_ivs:
            # Verify whether it's mentioned in title/arms as actual ClpP drug intervention
            arm_text = " ".join(str(ag.get("label") or "") + " " + str(ag.get("description") or "") for ag in arm_groups)
            matched_alt = match_clpp_agents_in_text(title + " " + official_title + " " + arm_text)
            if not matched_alt:
                excluded_non_clpp += 1
                continue
            agents_in_ivs = matched_alt

        # Deterministic ordering of matched ClpP agents
        agent_rank = {ag: idx for idx, ag in enumerate(CLPP_AGENTS.keys())}
        agents_in_ivs = sorted(set(agents_in_ivs), key=lambda ag: (agent_rank.get(ag, 99), ag))

        # Strict experimental ClpP-arm parsing for Monotherapy vs Combination
        # Exclude comparator/placebo/no-intervention arms so crossover prose (e.g. NCT05476939 everolimus) is never miscounted
        has_clpp_mono_arm = False
        has_clpp_combo_arm = False
        partner_classes: set[str] = set()

        def match_partner_classes(text: str) -> set[str]:
            tl = text.lower()
            found_p: set[str] = set()
            for pcls, pats in PARTNER_PATTERNS:
                if any(re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", tl) for p in pats):
                    found_p.add(pcls)
            return found_p

        clpp_arms = []
        for ag in arm_groups:
            lbl = str(ag.get("label") or "")
            atype = str(ag.get("type") or "").upper()
            adesc = str(ag.get("description") or "")
            if atype in ("ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "NO_INTERVENTION", "SHAM_COMPARATOR"):
                continue
            arm_ivs = iv_by_label.get(lbl, [])
            # Match ClpP on linked interventions or arm label (avoid matching crossover mention in unrelated arm prose)
            arm_has_clpp = any(x["is_clpp"] for x in arm_ivs) or bool(match_clpp_agents_in_text(lbl))
            if not arm_has_clpp and not arm_ivs:
                arm_has_clpp = bool(match_clpp_agents_in_text(adesc))
            if not arm_has_clpp:
                continue
            clpp_arms.append((lbl, adesc, arm_ivs))

            non_clpp_active_ivs = [
                x for x in arm_ivs
                if not x["is_clpp"]
                and x["type"] in ("DRUG", "BIOLOGICAL", "RADIATION", "COMBINATION_PRODUCT")
                and not is_probe_or_non_partner(x["name"])
            ]
            # Also detect co-administered partner embedded in ClpP arm label or ClpP intervention name/otherNames (e.g. NCT03791398 ONC201+Nivolumab)
            clpp_arm_embedded_txt = " ".join([lbl] + [x["name_others"] for x in arm_ivs if x["is_clpp"]])
            embedded_partners = match_partner_classes(clpp_arm_embedded_txt)

            if non_clpp_active_ivs or embedded_partners:
                has_clpp_combo_arm = True
                partner_classes.update(embedded_partners)
                for x in non_clpp_active_ivs:
                    # Match strictly against intervention name + otherNames first (prevents matching comparator text in RT description!)
                    found_x = match_partner_classes(x["name_others"])
                    if found_x:
                        partner_classes.update(found_x)
                    else:
                        partner_classes.add("Other_Therapeutic_Partner")
            else:
                has_clpp_mono_arm = True

        # Fallback if armGroups lacked armGroupLabels mappings
        if not clpp_arms:
            other_active = [
                iv for iv in interventions
                if str(iv.get("name") or "") not in clpp_iv_names
                and str(iv.get("type") or "").upper() in ("DRUG", "BIOLOGICAL", "RADIATION", "COMBINATION_PRODUCT")
                and not is_probe_or_non_partner(str(iv.get("name") or ""))
            ]
            if other_active:
                has_clpp_combo_arm = True
                for iv in other_active:
                    txt_x = " ".join([str(iv.get("name") or "")] + [str(o) for o in (iv.get("otherNames") or [])])
                    found_x = match_partner_classes(txt_x)
                    if found_x:
                        partner_classes.update(found_x)
                    else:
                        partner_classes.add("Other_Therapeutic_Partner")
            else:
                has_clpp_mono_arm = True

        if has_clpp_combo_arm and has_clpp_mono_arm:
            regimen_type = "Both_Mono_and_Combo"
        elif has_clpp_combo_arm:
            regimen_type = "Combination"
        else:
            regimen_type = "Monotherapy"

        phases = dsm.get("phases") or []
        phase_str = "/".join(phases) if phases else "NA"
        status = str(stm.get("overallStatus") or "UNKNOWN")
        if status in ACTIVE_STATUSES:
            status_bucket = "Active"
        elif status == "COMPLETED":
            status_bucket = "Completed"
        elif status in DISCONTINUED_STATUSES:
            status_bucket = "Discontinued"
        else:
            status_bucket = "Unknown_Other"

        enr_info = dsm.get("enrollmentInfo") or {}
        enrollment = int(enr_info.get("count") or 0)
        enr_type = str(enr_info.get("type") or "UNKNOWN")

        start_dt = str((stm.get("startDateStruct") or {}).get("date") or "")
        start_yr_m = re.match(r"^(\d{4})", start_dt)
        start_year = int(start_yr_m.group(1)) if start_yr_m else None

        conds = [str(c) for c in (cndm.get("conditions") or [])]
        indication_bucket = classify_indication(conds, title)
        is_healthy_pk = int(indication_bucket == "Healthy_PK_Other")

        min_age_str = str(elm.get("minimumAge") or "")
        min_age_yr = parse_age_years(min_age_str)
        std_ages = [str(x).upper() for x in (elm.get("stdAges") or [])]
        pediatric_eligible = int(("CHILD" in std_ages) or (min_age_yr is not None and min_age_yr < 18.0))
        adult_eligible = int(("ADULT" in std_ages) or ("OLDER_ADULT" in std_ages) or (min_age_yr is None or min_age_yr >= 18.0))
        if pediatric_eligible and adult_eligible:
            age_cohort = "Pediatric_and_Adult"
        elif pediatric_eligible:
            age_cohort = "Pediatric_Only"
        else:
            age_cohort = "Adult_Only"

        lead_sponsor = str((spm.get("leadSponsor") or {}).get("name") or "")
        sponsor_class = str((spm.get("leadSponsor") or {}).get("class") or "")

        primary_agent = agents_in_ivs[0]
        rows.append({
            "nct_id": nct,
            "primary_agent": primary_agent,
            "all_clpp_agents": ";".join(agents_in_ivs),
            "phase": phase_str,
            "status": status,
            "status_bucket": status_bucket,
            "enrollment": enrollment,
            "enrollment_type": enr_type,
            "start_year": start_year if start_year is not None else "",
            "indication_bucket": indication_bucket,
            "is_healthy_pk": is_healthy_pk,
            "regimen_type": regimen_type,
            "includes_combination": int(has_clpp_combo_arm),
            "partner_classes": ";".join(sorted(partner_classes)) if partner_classes else "None",
            "pediatric_eligible": pediatric_eligible,
            "age_cohort": age_cohort,
            "min_age": min_age_str,
            "sponsor_class": sponsor_class,
            "lead_sponsor": lead_sponsor,
            "conditions": "; ".join(conds[:4]),
            "brief_title": title[:160],
        })

    df = pd.DataFrame(rows).sort_values(["primary_agent", "nct_id"]).reset_index(drop=True)
    onc = df[df["is_healthy_pk"] == 0].copy()

    # Exact summaries
    agent_summary = []
    for ag, grp in onc.groupby("primary_agent"):
        agent_summary.append({
            "agent": ag,
            "n_oncology_trials": int(len(grp)),
            "active": int((grp["status_bucket"] == "Active").sum()),
            "completed": int((grp["status_bucket"] == "Completed").sum()),
            "discontinued": int((grp["status_bucket"] == "Discontinued").sum()),
            "unknown": int((grp["status_bucket"] == "Unknown_Other").sum()),
            "combo_trials": int((grp["includes_combination"] == 1).sum()),
            "pediatric_trials": int((grp["pediatric_eligible"] == 1).sum()),
            "glioma_cns_trials": int((grp["indication_bucket"] == "H3K27M_DMG_Glioma_CNS").sum()),
            "total_enrollment": int(grp["enrollment"].sum()),
        })
    agent_summary.sort(key=lambda x: (-x["n_oncology_trials"], x["agent"]))

    ind_summary = []
    for ind, grp in onc.groupby("indication_bucket"):
        ind_summary.append({
            "indication_bucket": ind,
            "n_trials": int(len(grp)),
            "active": int((grp["status_bucket"] == "Active").sum()),
            "completed": int((grp["status_bucket"] == "Completed").sum()),
            "discontinued": int((grp["status_bucket"] == "Discontinued").sum()),
            "combo_trials": int((grp["includes_combination"] == 1).sum()),
            "pediatric_trials": int((grp["pediatric_eligible"] == 1).sum()),
            "total_enrollment": int(grp["enrollment"].sum()),
        })
    ind_summary.sort(key=lambda x: (-x["n_trials"], x["indication_bucket"]))

    # Fisher exact: Active retention in Glioma/CNS vs Non-CNS oncology; Combo vs Mono active retention
    gli = onc[onc["indication_bucket"] == "H3K27M_DMG_Glioma_CNS"]
    nongli = onc[onc["indication_bucket"] != "H3K27M_DMG_Glioma_CNS"]
    g_act, g_non = int((gli["status_bucket"] == "Active").sum()), int((gli["status_bucket"] != "Active").sum())
    ng_act, ng_non = int((nongli["status_bucket"] == "Active").sum()), int((nongli["status_bucket"] != "Active").sum())
    or_g, p_g = stats.fisher_exact([[g_act, g_non], [ng_act, ng_non]])

    mono = onc[onc["includes_combination"] == 0]
    combo = onc[onc["includes_combination"] == 1]
    c_act, c_non = int((combo["status_bucket"] == "Active").sum()), int((combo["status_bucket"] != "Active").sum())
    m_act, m_non = int((mono["status_bucket"] == "Active").sum()), int((mono["status_bucket"] != "Active").sum())
    or_cm, p_cm = stats.fisher_exact([[c_act, c_non], [m_act, m_non]])

    p_counter = Counter()
    for s in onc["partner_classes"]:
        if s and s != "None":
            for p in s.split(";"):
                p_counter[p] += 1

    p3_trials = onc[onc["phase"].str.contains("PHASE3", na=False)][
        ["nct_id", "primary_agent", "phase", "status", "indication_bucket", "regimen_type", "enrollment", "brief_title"]
    ].to_dict(orient="records")

    summary = {
        "raw_nct_candidates_retrieved": len(raw_by_nct),
        "excluded_non_interventional_or_non_clpp": excluded_non_clpp,
        "excluded_expanded_access_protocols": excluded_expanded_access,
        "total_interventional_clpp_trials": int(len(df)),
        "healthy_pk_trials": int((df["is_healthy_pk"] == 1).sum()),
        "oncology_therapeutic_trials": int(len(onc)),
        "total_oncology_enrollment": int(onc["enrollment"].sum()),
        "total_all_enrollment": int(df["enrollment"].sum()),
        "enrollment_type_oncology_counts": {k: int(v) for k, v in onc["enrollment_type"].value_counts().items()},
        "enrollment_type_oncology_sums": {k: int(v) for k, v in onc.groupby("enrollment_type")["enrollment"].sum().items()},
        "phase_counts_oncology": {k: int(v) for k, v in onc["phase"].value_counts().items()},
        "status_bucket_oncology": {k: int(v) for k, v in onc["status_bucket"].value_counts().items()},
        "regimen_counts_oncology": {k: int(v) for k, v in onc["regimen_type"].value_counts().items()},
        "age_cohort_oncology": {k: int(v) for k, v in onc["age_cohort"].value_counts().items()},
        "pediatric_eligible_oncology_n": int((onc["pediatric_eligible"] == 1).sum()),
        "pediatric_eligible_oncology_pct": round(100.0 * float((onc["pediatric_eligible"] == 1).sum()) / len(onc), 1) if len(onc) else 0.0,
        "glioma_vs_non_glioma_active_fisher": {
            "table_2x2": [[g_act, g_non], [ng_act, ng_non]],
            "glioma_active_pct": round(100.0 * g_act / len(gli), 1) if len(gli) else 0.0,
            "non_glioma_active_pct": round(100.0 * ng_act / len(nongli), 1) if len(nongli) else 0.0,
            "odds_ratio": "Inf" if math.isinf(or_g) else round(float(or_g), 2),
            "fisher_p": float(p_g),
        },
        "combo_vs_mono_active_fisher": {
            "table_2x2": [[c_act, c_non], [m_act, m_non]],
            "combo_active_pct": round(100.0 * c_act / len(combo), 1) if len(combo) else 0.0,
            "mono_active_pct": round(100.0 * m_act / len(mono), 1) if len(mono) else 0.0,
            "odds_ratio": "Inf" if math.isinf(or_cm) else round(float(or_cm), 2),
            "fisher_p": float(p_cm),
        },
        "partner_class_counts_oncology": dict(p_counter.most_common()),
        "phase3_trials": p3_trials,
        "indication_summary": ind_summary,
        "agent_summary": agent_summary,
    }
    print(f"  Total interventional ClpP trials: {len(df)} (Oncology={len(onc)}, Healthy/PK={summary['healthy_pk_trials']}, Oncology Enrollment={summary['total_oncology_enrollment']:,})")
    for a in agent_summary:
        print(f"    {a['agent']:24s}: n={a['n_oncology_trials']:2d} (Act={a['active']}, Comp={a['completed']}, Disc={a['discontinued']}, Combo={a['combo_trials']}, Ped={a['pediatric_trials']}, Glioma={a['glioma_cns_trials']}, Enr={a['total_enrollment']:,})")
    return df, summary


def run_opentargets_audit() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[2/2] Querying live Open Targets Platform v4 GraphQL for 10-gene mitochondrial proteostasis & imipridone axis...")
    map_q = """
    query MapGenes($terms: [String!]!) {
      mapIds(queryTerms: $terms, entityNames: ["target"]) {
        mappings {
          term
          hits {
            id
            name
            entity
          }
        }
      }
    }
    """
    m_res = fetch_json_cached(
        OT_API, None, "ot_map_genes.json", method="POST",
        json_body={"query": map_q, "variables": {"terms": AXIS_GENES}},
    )
    ens_map: dict[str, str] = {}
    for mp in m_res["data"]["mapIds"]["mappings"]:
        term = mp["term"]
        for h in mp["hits"]:
            if h["name"].upper() == term.upper():
                ens_map[term] = h["id"]
                break
        if term not in ens_map and mp["hits"]:
            ens_map[term] = mp["hits"][0]["id"]

    tgt_q = """
    query TargetAxis($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          exp
          obs
          oe
          oeLower
          oeUpper
          score
          upperRank
          upperBin6
        }
        tractability {
          label
          modality
          value
        }
        safetyLiabilities {
          event
          datasource
          effects {
            direction
            dosing
          }
        }
      }
    }
    """
    ids_ordered = [ens_map[g] for g in AXIS_GENES]
    t_res = fetch_json_cached(
        OT_API, None, "ot_target_axis.json", method="POST",
        json_body={"query": tgt_q, "variables": {"ids": ids_ordered}},
    )

    by_sym = {t["approvedSymbol"]: t for t in t_res["data"]["targets"]}
    rows: list[dict[str, Any]] = []
    safety_details: dict[str, list[dict[str, Any]]] = {}

    for g in AXIS_GENES:
        t = by_sym[g]
        gc = {c["constraintType"]: c for c in (t.get("geneticConstraint") or [])}
        lof = gc.get("lof") or {}
        mis = gc.get("mis") or {}
        syn = gc.get("syn") or {}

        sm_tract = {tr["label"]: bool(tr["value"]) for tr in (t.get("tractability") or []) if tr.get("modality") == "SM"}
        s_liabs = t.get("safetyLiabilities") or []
        safety_events = sorted({str(s.get("event") or "") for s in s_liabs if s.get("event")})
        safety_details[g] = [
            {"event": s.get("event"), "datasource": s.get("datasource"), "effects": s.get("effects")}
            for s in s_liabs
        ]

        row = {
            "gene": g,
            "ensembl_id": t["id"],
            "functional_role": GENE_ROLES[g],
            "approved_name": t["approvedName"],
            "lof_oe": round(float(lof["oe"]), 3) if lof.get("oe") is not None else "",
            "lof_oe_upper_loeuf": round(float(lof["oeUpper"]), 3) if lof.get("oeUpper") is not None else "",
            "lof_pLI": round(float(lof["score"]), 4) if lof.get("score") is not None else "",
            "mis_oe": round(float(mis["oe"]), 3) if mis.get("oe") is not None else "",
            "mis_z_score": round(float(mis["score"]), 2) if mis.get("score") is not None else "",
            "syn_oe": round(float(syn["oe"]), 3) if syn.get("oe") is not None else "",
            "sm_approved_drug": int(sm_tract.get("Approved Drug", False)),
            "sm_clinical_precedence": int(sm_tract.get("Advanced Clinical", False) or sm_tract.get("Phase 1 Clinical", False) or sm_tract.get("Approved Drug", False)),
            "sm_structure_with_ligand": int(sm_tract.get("Structure with Ligand", False)),
            "sm_high_quality_pocket": int(sm_tract.get("High-Quality Ligand", False) or sm_tract.get("High-Quality Pocket", False)),
            "n_safety_liabilities": len(s_liabs),
            "n_unique_safety_events": len(safety_events),
            "safety_events_sample": "; ".join(safety_events[:5]) if safety_events else "None",
        }
        rows.append(row)
        print(
            f"  {g:6s} ({t['id']}): LOEUF={row['lof_oe_upper_loeuf']} | pLI={row['lof_pLI']} | "
            f"MisZ={row['mis_z_score']} | SM_Lig={row['sm_structure_with_ligand']} | SafetyRecords={row['n_safety_liabilities']} (UniqueEvents={row['n_unique_safety_events']})"
        )

    df_ot = pd.DataFrame(rows)
    ot_summary = {
        "axis_genes": AXIS_GENES,
        "n_genes": len(rows),
        "gnomad_loeuf_convention": "Open Targets Platform v4 reports gnomAD v4 genetic constraint (recommended LoF-intolerance threshold LOEUF < 0.60, vs legacy gnomAD v2.1.1 LOEUF < 0.35; LONP1, HSPD1, HSPE1, and DRD2 all sit in top constrained sextile upperBin6=0 with pLI >= 0.99).",
        "safety_liabilities_metric_note": "n_safety_liabilities reports total Open Targets target safetyLiability records (n_unique_safety_events counts deduplicated event terms). Zero records reflects curation scope rather than proven absence of toxicity (shared by haploinsufficient LONP1, HSPD1, and HSPE1).",
        "clpp_constraint": next(r for r in rows if r["gene"] == "CLPP"),
        "most_lof_constrained_gene": min((r for r in rows if r["lof_oe_upper_loeuf"] != ""), key=lambda x: float(x["lof_oe_upper_loeuf"]))["gene"],
        "most_missense_constrained_gene": max((r for r in rows if r["mis_z_score"] != ""), key=lambda x: float(x["mis_z_score"]))["gene"],
        "genes_with_safety_liabilities": {r["gene"]: r["n_safety_liabilities"] for r in rows if r["n_safety_liabilities"] > 0},
        "genes_with_unique_safety_events": {r["gene"]: r["n_unique_safety_events"] for r in rows if r["n_unique_safety_events"] > 0},
        "safety_details": safety_details,
    }
    return df_ot, ot_summary


def main() -> None:
    df_ct, ct_sum = run_ctgov_audit()
    df_ct.to_csv(ROOT / "clpp_clinical_trials.csv", index=False)
    (ROOT / "clpp_clinical_trials_summary.json").write_text(json.dumps(ct_sum, indent=2), encoding="utf-8")

    df_ot, ot_sum = run_opentargets_audit()
    df_ot.to_csv(ROOT / "clpp_opentargets_constraint.csv", index=False)
    (ROOT / "clpp_opentargets_summary.json").write_text(json.dumps(ot_sum, indent=2), encoding="utf-8")

    print("\n[DONE] Wrote clpp_clinical_trials.csv, clpp_clinical_trials_summary.json, clpp_opentargets_constraint.csv, clpp_opentargets_summary.json")


if __name__ == "__main__":
    main()
