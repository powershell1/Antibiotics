"""Shared constants: logger, antibiotic vocabulary, pathways, journal palette."""

from __future__ import annotations

import logging

LOGGER = logging.getLogger("COLLATE-PA-REAL")

ANTIBIOTICS = ["CIP", "TOB", "MEM", "CAZ", "TZP", "FEP", "GEN", "CAR"]
ANTIBIOTIC_NAMES = {
    "CIP": "Ciprofloxacin",
    "TOB": "Tobramycin",
    "MEM": "Meropenem",
    "CAZ": "Ceftazidime",
    "TZP": "Piperacillin/Tazobactam",
    "FEP": "Cefepime",
    "GEN": "Gentamicin",
    "CAR": "Carbenicillin",
    "CFR": "Cefuroxime",
    "CHL": "Chloramphenicol",
    "NIT": "Nitrofurantoin",
    "PLB": "Polymyxin B",
    "STR": "Streptomycin",
    "TET": "Tetracycline",
    "TRM": "Trimethoprim",
}
PATHWAYS = ["Efflux_Pump", "Biofilm", "Oxidative_Stress", "Quorum_Sensing"]

JOURNAL_NAVY = "#1A365D"
JOURNAL_BLUE = "#2B6CB0"
JOURNAL_SLATE = "#718096"
JOURNAL_LIGHT_SLATE = "#A0AEC0"
JOURNAL_AXIS = "#CBD5E0"
JOURNAL_GRID = "#E2E8F0"
JOURNAL_TEXT = "#1A202C"
JOURNAL_INACTIVE = "#E2E8F0"
JOURNAL_INACTIVE_TEXT = "#718096"
JOURNAL_WARNING = "#E53E3E"
JOURNAL_WARNING_DARK = "#9B2C2C"
MODEL_COLOR_MAP = {
    "GBSA + ssGSEA": JOURNAL_NAVY,
    "GBSA + Pathway PCA": JOURNAL_SLATE,
}
