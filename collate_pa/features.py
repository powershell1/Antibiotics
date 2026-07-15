"""Biologically grounded pathway feature engineering (ssGSEA and pathway PCA)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import gseapy as gp
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .constants import LOGGER, PATHWAYS


class BiologicalFeatureEngineer:
    """
    Build biologically grounded pathway features for COLLATE-PA.

    Two feature views are supported:

    1. ssGSEA main architecture:
       Single-sample Gene Set Enrichment Analysis converts each sample's ranked
       transcriptome into pathway enrichment scores. The rank-based formulation
       is attractive for public GEO compendia because it reduces sensitivity to
       library size, platform scale, and batch-specific count magnitude.

    2. Pathway-level PCA baseline:
       PCA compresses raw expression inside each pathway into PC1. PCA is not
       fit here for evaluation; a dedicated transformer fits it inside each LOSO
       training fold to prevent held-out strain information from entering the
       baseline representation.
    """

    CURATED_PATHWAY_LOCI = {
        "Efflux_Pump": [
            "PA0424",
            "PA0425",
            "PA0426",
            "PA2018",
            "PA2019",
            "PA2020",
            "PA2493",
            "PA4205",
            "PA4206",
            "PA4207",
            "PA4598",
            "PA4599",
            "PA4600",
            "PA4601",
            "PA0958",
        ],
        "Biofilm": [
            "PA2231",
            "PA2232",
            "PA2233",
            "PA2234",
            "PA2235",
            "PA3058",
            "PA3059",
            "PA3060",
            "PA3061",
            "PA3540",
            "PA3541",
            "PA4625",
            "PA4626",
        ],
        "Oxidative_Stress": ["PA4236", "PA4366", "PA3529", "PA5344", "PA4468", "PA0848", "PA2826"],
        "Quorum_Sensing": ["PA1430", "PA1432", "PA3476", "PA3477", "PA0996", "PA0997", "PA1000", "PA1003"],
    }

    PATHWAY_KEYWORDS = {
        "Efflux_Pump": ["efflux", "mex", "opr", "multidrug", "pump"],
        "Biofilm": ["biofilm", "alginate", "pel", "psl", "matrix", "adhesin"],
        "Oxidative_Stress": ["oxidative", "catalase", "superoxide", "peroxide", "oxy", "sod", "kat"],
        "Quorum_Sensing": ["quorum", "las", "rhl", "pqs", "autoinducer"],
    }

    def __init__(self, min_genes_per_pathway: int = 2) -> None:
        self.min_genes_per_pathway = min_genes_per_pathway
        self.pathway_genes_: Dict[str, List[str]] = {}

    def transform(
        self, expression: pd.DataFrame, gene_map: pd.DataFrame, annotations: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
        """Return ssGSEA pathway scores and the pathway gene dictionary."""
        self.pathway_genes_ = self.build_pathway_gene_sets(expression, gene_map, annotations)
        ssgsea_scores = self.compute_ssgsea_scores(expression, self.pathway_genes_)
        return ssgsea_scores, self.pathway_genes_

    def build_pathway_gene_sets(
        self, expression: pd.DataFrame, gene_map: pd.DataFrame, annotations: pd.DataFrame
    ) -> Dict[str, List[str]]:
        """Intersect curated and public-annotation pathway markers with observed GEO genes."""
        gene_columns = [column for column in expression.columns if column != "Sample_ID"]
        available = set(gene_columns)
        annotation_gene_sets = self._pathways_from_annotations(annotations)
        pathway_genes: Dict[str, List[str]] = {}

        for pathway in PATHWAYS:
            candidates = set(self.CURATED_PATHWAY_LOCI[pathway]) | set(annotation_gene_sets.get(pathway, []))
            present = sorted(gene for gene in candidates if gene in available)
            if len(present) < self.min_genes_per_pathway:
                present = self._keyword_rescue_genes(pathway, gene_map, available)
            pathway_genes[pathway] = present
            if len(present) < self.min_genes_per_pathway:
                LOGGER.warning(
                    "Pathway %s has only %d mapped genes; ssGSEA/PCA scores may be unstable.",
                    pathway,
                    len(present),
                )
        return pathway_genes

    def compute_ssgsea_scores(self, expression: pd.DataFrame, pathway_genes: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Compute ssGSEA scores with gseapy and deterministic fallback.

        gseapy implements the rank-walk enrichment statistic. If gseapy fails
        because a public dataset has too few mapped genes or an unexpected
        matrix format, the fallback uses a transparent rank-percentile mean per
        gene set, standardized across samples.
        """
        valid_sets = {name: genes for name, genes in pathway_genes.items() if genes}
        if not valid_sets:
            return pd.DataFrame({"Sample_ID": expression["Sample_ID"], **{pathway: 0.0 for pathway in PATHWAYS}})

        gene_columns = [column for column in expression.columns if column != "Sample_ID"]
        expr = expression.set_index("Sample_ID")[gene_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        expr = np.log1p(expr).T

        try:
            result = gp.ssgsea(
                data=expr,
                gene_sets=valid_sets,
                outdir=None,
                sample_norm_method="rank",
                no_plot=True,
                processes=1,
                min_size=1,
                max_size=10_000,
                seed=42,
                verbose=False,
            )
            scores = self._parse_gseapy_ssgsea_result(result.res2d, expression["Sample_ID"].astype(str).tolist())
            LOGGER.info("Computed ssGSEA pathway scores with gseapy.")
            return scores
        except Exception as exc:
            LOGGER.warning("gseapy ssGSEA failed; using deterministic rank fallback. Reason: %s", exc)
            return self._rank_based_ssgsea_fallback(expression, valid_sets)

    @staticmethod
    def _parse_gseapy_ssgsea_result(res2d: pd.DataFrame, sample_ids: List[str]) -> pd.DataFrame:
        """Normalize gseapy result layouts across package versions."""
        scores = pd.DataFrame({"Sample_ID": sample_ids})
        if {"Name", "Term", "ES"}.issubset(res2d.columns):
            pivot = res2d.pivot(index="Name", columns="Term", values="ES").reindex(sample_ids)
        elif {"Name", "Term", "NES"}.issubset(res2d.columns):
            pivot = res2d.pivot(index="Name", columns="Term", values="NES").reindex(sample_ids)
        else:
            pivot = res2d.copy()
            if "Term" in pivot.columns:
                pivot = pivot.set_index("Term").T
            pivot = pivot.reindex(sample_ids)
        for pathway in PATHWAYS:
            scores[pathway] = pd.to_numeric(pivot.get(pathway, 0.0), errors="coerce").fillna(0.0).to_numpy()
        scores[PATHWAYS] = StandardScaler().fit_transform(scores[PATHWAYS])
        return scores

    @staticmethod
    def _rank_based_ssgsea_fallback(expression: pd.DataFrame, pathway_genes: Dict[str, List[str]]) -> pd.DataFrame:
        gene_columns = [column for column in expression.columns if column != "Sample_ID"]
        expr = expression.set_index("Sample_ID")[gene_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        ranks = np.log1p(expr).rank(axis=1, pct=True)
        scores = pd.DataFrame({"Sample_ID": expression["Sample_ID"]})
        for pathway in PATHWAYS:
            present = [gene for gene in pathway_genes.get(pathway, []) if gene in ranks.columns]
            scores[pathway] = ranks[present].mean(axis=1).to_numpy() if present else 0.0
        scores[PATHWAYS] = StandardScaler().fit_transform(scores[PATHWAYS])
        return scores

    def _pathways_from_annotations(self, annotations: pd.DataFrame) -> Dict[str, List[str]]:
        gene_sets = {pathway: [] for pathway in PATHWAYS}
        if annotations.empty:
            return gene_sets
        for _, row in annotations.iterrows():
            text = " ".join(str(row.get(col, "")) for col in annotations.columns).lower()
            gene_id = str(row.get("Gene_ID", ""))
            for pathway, keywords in self.PATHWAY_KEYWORDS.items():
                if gene_id and any(keyword in text for keyword in keywords):
                    gene_sets[pathway].append(gene_id)
        return gene_sets

    def _keyword_rescue_genes(self, pathway: str, gene_map: pd.DataFrame, available: set[str]) -> List[str]:
        keywords = self.PATHWAY_KEYWORDS[pathway]
        rows = gene_map.copy()
        rows["Search_Text"] = rows.astype(str).agg(" ".join, axis=1).str.lower()
        rescued = rows[rows["Search_Text"].map(lambda text: any(keyword in text for keyword in keywords))]
        genes = [gene for gene in rescued["Gene_ID"].dropna().astype(str).unique() if gene in available]
        return sorted(genes)


class PathwayPCATransformer:
    """
    Fold-local pathway PCA baseline.

    For each pathway, raw log-expression of mapped genes is standardized on the
    training fold and compressed to PC1. PC1 captures dominant mathematical
    variance inside the pathway but does not use ssGSEA's rank-walk biology.
    """

    def __init__(self, pathway_genes: Dict[str, List[str]]) -> None:
        self.pathway_genes = pathway_genes
        self.scalers_: Dict[str, StandardScaler] = {}
        self.pcas_: Dict[str, PCA] = {}
        self.genes_: Dict[str, List[str]] = {}

    def fit(self, expression: pd.DataFrame, sample_ids: Iterable[str]) -> "PathwayPCATransformer":
        expr = self._expression_by_sample(expression, sample_ids)
        for pathway in PATHWAYS:
            genes = [gene for gene in self.pathway_genes.get(pathway, []) if gene in expr.columns]
            self.genes_[pathway] = genes
            if len(genes) < 2 or expr.shape[0] < 2:
                continue
            matrix = np.log1p(expr[genes])
            scaler = StandardScaler()
            scaled = scaler.fit_transform(matrix)
            pca = PCA(n_components=1, random_state=42)
            pca.fit(scaled)
            self.scalers_[pathway] = scaler
            self.pcas_[pathway] = pca
        return self

    def transform(self, expression: pd.DataFrame, sample_ids: Iterable[str]) -> pd.DataFrame:
        expr = self._expression_by_sample(expression, sample_ids)
        features = pd.DataFrame({"Sample_ID": list(sample_ids)})
        for pathway in PATHWAYS:
            genes = self.genes_.get(pathway, [])
            column = f"{pathway}_PCA_PC1"
            if pathway not in self.pcas_ or not genes:
                features[column] = 0.0
                continue
            matrix = np.log1p(expr.reindex(columns=genes, fill_value=0.0))
            scaled = self.scalers_[pathway].transform(matrix)
            features[column] = self.pcas_[pathway].transform(scaled).ravel()
        return features

    @staticmethod
    def _expression_by_sample(expression: pd.DataFrame, sample_ids: Iterable[str]) -> pd.DataFrame:
        sample_list = list(sample_ids)
        expr = expression.set_index("Sample_ID").reindex(sample_list)
        return expr.apply(pd.to_numeric, errors="coerce").fillna(0.0)
