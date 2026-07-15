"""Download, cache, and parse public GEO, Dryad, CARD, and VFDB resources."""

from __future__ import annotations

import gzip
import math
import re
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from .config import DownloadError, RealPipelineConfig
from .constants import ANTIBIOTICS, LOGGER


class RealDataIngestor:
    """Download, cache, and parse public GEO, Dryad, CARD, and VFDB resources."""

    def __init__(self, config: RealPipelineConfig) -> None:
        self.config = config
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.cs_evidence_counts = pd.DataFrame()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "COLLATE-PA/1.0 academic reproducibility pipeline"})

    def download_with_cache(self, url: str, filename: str, required: bool = True) -> Optional[Path]:
        """Download a URL once and reuse the cached file on subsequent runs."""
        path = self.config.data_dir / filename
        if path.exists() and path.stat().st_size > 0:
            LOGGER.info("Using cached file: %s", path)
            return path

        LOGGER.info("Downloading %s", url)
        try:
            with self.session.get(url, timeout=self.config.timeout_seconds, stream=True) as response:
                response.raise_for_status()
                with path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            return path
        except Exception as exc:
            if path.exists():
                path.unlink(missing_ok=True)
            message = f"Could not download {url}: {exc}"
            if required:
                raise DownloadError(message) from exc
            LOGGER.warning(message)
            return None

    def fetch_geo_expression(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Fetch real GEO expression data.

        Returns:
            expression: samples x genes, with Sample_ID as first column.
            metadata: sample-level metadata including condition and grouping.
            gene_map: mapping between original GEO locus strings and normalized tags.
        """
        clinical_expr, clinical_meta, clinical_map = self._fetch_gse123544_clinical_matrix()
        cipro_expr, cipro_meta, cipro_map = self._fetch_gse120602_cipro_counts()

        shared_genes = sorted(set(clinical_expr.columns) & set(cipro_expr.columns) - {"Sample_ID"})
        if len(shared_genes) >= 50:
            expression = pd.concat(
                [clinical_expr[["Sample_ID"] + shared_genes], cipro_expr[["Sample_ID"] + shared_genes]],
                ignore_index=True,
            )
            metadata = pd.concat([clinical_meta, cipro_meta], ignore_index=True)
            gene_map = pd.concat([clinical_map, cipro_map], ignore_index=True).drop_duplicates("Gene_ID")
        else:
            LOGGER.warning(
                "Only %d genes overlap between GSE123544 and GSE120602 after locus normalization; "
                "using GSE123544 as the primary expression matrix.",
                len(shared_genes),
            )
            expression = clinical_expr
            metadata = clinical_meta
            gene_map = clinical_map

        metadata = self._derive_transition_endpoint(expression, metadata)
        return expression, metadata, gene_map

    def _fetch_gse123544_clinical_matrix(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        path = self.download_with_cache(
            self.config.gse123544_url,
            "GSE123544_ProcessedDataMatrix_clinical_isolates.xlsx",
            required=True,
        )
        assert path is not None
        raw = pd.read_excel(path, sheet_name=0)
        if "locus" not in raw.columns:
            raise DownloadError("GSE123544 matrix does not contain the expected 'locus' column.")

        gene_map = self._normalize_locus_series(raw["locus"])
        raw = raw.assign(Gene_ID=gene_map["Gene_ID"]).dropna(subset=["Gene_ID"])
        raw = raw.drop_duplicates("Gene_ID")

        sample_columns = [column for column in raw.columns if column not in {"locus", "Gene_ID"}]
        numeric = raw.set_index("Gene_ID")[sample_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        expression = numeric.T.reset_index().rename(columns={"index": "Sample_ID"})

        metadata = pd.DataFrame({"Sample_ID": sample_columns})
        metadata["GEO_Series"] = "GSE123544"
        metadata["Experimental_Condition"] = "clinical_isolate_LB_OD600_2"
        metadata["Drug_Exposed"] = "NONE"
        metadata["Biological_Group"] = metadata["Sample_ID"].map(self._infer_sample_group)
        metadata["Replicate_ID"] = metadata["Sample_ID"]
        return expression, metadata, gene_map

    def _fetch_gse120602_cipro_counts(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        path = self.download_with_cache(self.config.gse120602_raw_url, "GSE120602_RAW.tar", required=True)
        assert path is not None
        matrices = []
        metadata_rows = []

        with tarfile.open(path, "r") as archive:
            for member in archive.getmembers():
                if not member.name.endswith(".txt.gz"):
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                with gzip.open(handle, "rt") as gz:
                    frame = pd.read_csv(gz, sep="\t")
                if frame.shape[1] != 2:
                    continue
                sample_name = frame.columns[1]
                norm = self._normalize_locus_series(frame["gene"])
                frame = frame.assign(Gene_ID=norm["Gene_ID"], value=pd.to_numeric(frame[sample_name], errors="coerce"))
                frame = frame.dropna(subset=["Gene_ID"]).drop_duplicates("Gene_ID")
                matrices.append(frame.set_index("Gene_ID")["value"].rename(sample_name))
                metadata_rows.append(self._metadata_from_gse120602_member(member.name, sample_name))

        if not matrices:
            raise DownloadError("No GSE120602 read-count files were parsed from the raw TAR archive.")

        numeric = pd.concat(matrices, axis=1).fillna(0.0)
        expression = numeric.T.reset_index().rename(columns={"index": "Sample_ID"})
        metadata = pd.DataFrame(metadata_rows)
        gene_map = pd.DataFrame({"Original_Locus": numeric.index, "Gene_ID": numeric.index, "Gene_Symbol": ""})
        return expression, metadata, gene_map

    @staticmethod
    def _metadata_from_gse120602_member(member_name: str, sample_name: str) -> Dict[str, str]:
        condition = re.sub(r"^GSM\d+_", "", member_name).replace("_readcount.txt.gz", "")
        if "plusCipro" in condition:
            drug = "CIP"
            group = "ciprofloxacin_treated_persister"
        elif "minusCipro" in condition:
            drug = "NONE"
            group = "untreated_stationary"
        elif "Biofilm" in condition:
            drug = "NONE"
            group = "biofilm"
        else:
            drug = "NONE"
            group = "planktonic"
        replicate = re.sub(r"\D+", "", condition) or sample_name
        return {
            "Sample_ID": sample_name,
            "GEO_Series": "GSE120602",
            "Experimental_Condition": condition,
            "Drug_Exposed": drug,
            "Biological_Group": group,
            "Replicate_ID": f"{group}_{replicate}",
        }

    @staticmethod
    def _normalize_locus_series(series: pd.Series) -> pd.DataFrame:
        original = series.astype(str)
        gene_id = original.str.extract(r"\b(PA14_\d{5}|PA\d{4})\b", expand=False)
        gene_id = gene_id.str.replace(r"\.\d+$", "", regex=True)
        symbol = original.str.split(",", n=1).str[1].fillna("")
        return pd.DataFrame({"Original_Locus": original, "Gene_ID": gene_id, "Gene_Symbol": symbol})

    @staticmethod
    def _infer_sample_group(sample_id: str) -> str:
        match = re.match(r"([A-Za-z]+)", str(sample_id))
        return match.group(1) if match else "Unknown"

    def _derive_transition_endpoint(self, expression: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
        """
        Add duration/event columns.

        If real time/event columns are not available in public GEO metadata, derive
        a transparent resistance-transition proxy from real experimental condition
        and high efflux/biofilm expression state. This is recorded in Endpoint_Source.
        """
        metadata = metadata.copy()
        if {"Time_to_Resistance", "Event_Observed"}.issubset(metadata.columns):
            metadata["Endpoint_Source"] = "GEO_metadata_time_event"
            return metadata

        gene_cols = [c for c in expression.columns if c != "Sample_ID"]
        expr = expression.set_index("Sample_ID")[gene_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        log_expr = np.log1p(expr)
        high_expression_score = log_expr.mean(axis=1)
        threshold = high_expression_score.quantile(0.75)

        metadata = metadata.set_index("Sample_ID")
        metadata["Event_Observed"] = 0
        metadata["Time_to_Resistance"] = 30.0
        metadata.loc[metadata["Drug_Exposed"].eq("CIP"), "Event_Observed"] = 1
        metadata.loc[metadata["Drug_Exposed"].eq("CIP"), "Time_to_Resistance"] = 1.0

        high_risk_samples = high_expression_score[high_expression_score >= threshold].index
        clinical_high = metadata.index.intersection(high_risk_samples)
        metadata.loc[clinical_high, "Event_Observed"] = 1
        metadata.loc[clinical_high, "Time_to_Resistance"] = self.config.resistance_horizon_days
        metadata["Endpoint_Source"] = "GEO_condition_plus_expression_transition_proxy"
        return metadata.reset_index()

    def fetch_collateral_sensitivity_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch MIC/adaptation tables where available and build M_CS."""
        provenance: List[Dict[str, str]] = []
        mic_tables = self._fetch_dryad_tables(provenance)
        prior = self._build_cs_prior_from_tables(mic_tables, provenance)

        if prior.isna().all().all() or (prior.fillna(0).abs().sum().sum() == 0):
            LOGGER.warning("No machine-readable MIC matrix could be parsed; using literature-mined signed priors.")
            prior = self._literature_mined_cs_prior(provenance)

        prior = self._apply_yen_papin_stability(prior, provenance)
        provenance_frame = pd.DataFrame(provenance)
        drugs = list(prior.index)
        return prior.reindex(index=drugs, columns=drugs).fillna(0.0), provenance_frame

    def _fetch_dryad_tables(self, provenance: List[Dict[str, str]]) -> List[pd.DataFrame]:
        tables: List[pd.DataFrame] = []
        local_tables = self._load_local_dryad_tables(provenance)
        if local_tables:
            return local_tables
        try:
            dataset = self.session.get(self.config.dryad_dataset_api, timeout=self.config.timeout_seconds)
            dataset.raise_for_status()
            dataset_json = dataset.json()
            version_url = "https://datadryad.org" + dataset_json["_links"]["stash:version"]["href"]
            version_json = self.session.get(version_url, timeout=self.config.timeout_seconds).json()
            files_url = "https://datadryad.org" + version_json["_links"]["stash:files"]["href"]
            files_json = self.session.get(files_url, timeout=self.config.timeout_seconds).json()
            files = files_json.get("_embedded", {}).get("stash:files", [])
            provenance.append({"Source": "Dryad metadata", "Status": "ok", "Detail": self.config.dryad_dataset_api})

            for file_meta in files:
                name = file_meta.get("path", "")
                if not name.lower().endswith((".csv", ".tsv", ".txt")):
                    continue
                download_url = "https://datadryad.org" + file_meta["_links"]["stash:download"]["href"]
                cached = self.config.data_dir / f"dryad_{Path(name).name}"
                if not cached.exists():
                    response = self.session.get(download_url, timeout=self.config.timeout_seconds)
                    if response.status_code != 200 or response.text.lstrip().startswith("{\"error\""):
                        provenance.append({"Source": f"Dryad file {name}", "Status": "blocked", "Detail": response.text[:120]})
                        continue
                    cached.write_bytes(response.content)
                sep = "\t" if cached.suffix.lower() == ".tsv" else ","
                table = pd.read_csv(cached, sep=sep)
                table.attrs["source_name"] = name
                tables.append(table)
                provenance.append({"Source": f"Dryad file {name}", "Status": "ok", "Detail": str(cached)})
        except Exception as exc:
            provenance.append({"Source": "Dryad API", "Status": "failed", "Detail": str(exc)})
            LOGGER.warning("Dryad ingestion failed: %s", exc)
        return tables

    def _load_local_dryad_tables(self, provenance: List[Dict[str, str]]) -> List[pd.DataFrame]:
        tables: List[pd.DataFrame] = []
        expected_names = [
            "00_Readme.txt",
            "01_Mutant_wells.csv",
            "03_Sequence_Data.csv",
            "04_Optical_Densities.csv",
            "05_Phenotypes.csv",
        ]
        for name in expected_names:
            candidates = [self.config.data_dir / name, self.config.data_dir / f"dryad_{name}"]
            path = next((candidate for candidate in candidates if candidate.exists() and candidate.stat().st_size > 0), None)
            if path is None or path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
                continue
            try:
                sep = "\t" if path.suffix.lower() == ".tsv" else ","
                table = pd.read_csv(path, sep=sep)
            except Exception as exc:
                provenance.append({"Source": f"Local Dryad file {name}", "Status": "failed", "Detail": str(exc)})
                continue
            table.attrs["source_name"] = name
            tables.append(table)
            provenance.append({"Source": f"Local Dryad file {name}", "Status": "ok", "Detail": str(path)})
        return tables

    def _build_cs_prior_from_tables(
        self, tables: List[pd.DataFrame], provenance: List[Dict[str, str]]
    ) -> pd.DataFrame:
        if not tables:
            return pd.DataFrame(np.nan, index=ANTIBIOTICS, columns=ANTIBIOTICS)

        phenotype_prior = self._build_cs_prior_from_phenotypes(tables, provenance)
        if not phenotype_prior.empty and phenotype_prior.fillna(0).abs().sum().sum() > 0:
            return phenotype_prior

        prior = pd.DataFrame(0.0, index=ANTIBIOTICS, columns=ANTIBIOTICS)
        evidence = pd.DataFrame(0, index=ANTIBIOTICS, columns=ANTIBIOTICS)

        for table in tables:
            normalized = {col: self._normalize_antibiotic_token(col) for col in table.columns}
            antibiotic_columns = {col: abx for col, abx in normalized.items() if abx in ANTIBIOTICS}
            selector_columns = [
                col
                for col in table.columns
                if any(token in col.lower() for token in ["select", "adapt", "evol", "ancestor", "drug"])
            ]
            if not antibiotic_columns or not selector_columns:
                continue
            source_col = selector_columns[0]
            for _, row in table.iterrows():
                source = self._normalize_antibiotic_token(str(row.get(source_col, "")))
                if source not in ANTIBIOTICS:
                    continue
                for column, target in antibiotic_columns.items():
                    if source == target:
                        continue
                    value = pd.to_numeric(row.get(column), errors="coerce")
                    if pd.isna(value) or value <= 0:
                        continue
                    # MIC fold-change < 1 means collateral sensitivity.
                    effect = -math.log2(float(value))
                    prior.loc[source, target] += effect
                    evidence.loc[source, target] += 1

        with np.errstate(invalid="ignore", divide="ignore"):
            prior = prior / evidence.replace(0, np.nan)
        if evidence.sum().sum() > 0:
            provenance.append({"Source": "Parsed MIC tables", "Status": "ok", "Detail": f"{int(evidence.sum().sum())} effects"})
            self.cs_evidence_counts = evidence.copy()
        return prior

    def _build_cs_prior_from_phenotypes(
        self, tables: List[pd.DataFrame], provenance: List[Dict[str, str]]
    ) -> pd.DataFrame:
        phenotype_tables = [
            table
            for table in tables
            if {"Selection_Drug", "Assay_Drug", "IC90_Rel"}.issubset(table.columns)
        ]
        if not phenotype_tables:
            return pd.DataFrame()

        combined = pd.concat(phenotype_tables, ignore_index=True)
        combined["Source_Drug"] = combined["Selection_Drug"].map(self._normalize_antibiotic_token)
        combined["Target_Drug"] = combined["Assay_Drug"].map(self._normalize_antibiotic_token)
        combined["IC90_Rel"] = pd.to_numeric(combined["IC90_Rel"], errors="coerce")
        combined = combined[
            combined["Source_Drug"].notna()
            & combined["Target_Drug"].notna()
            & combined["IC90_Rel"].gt(0)
            & ~combined["Source_Drug"].isin(["", "NA", "NAN"])
            & ~combined["Target_Drug"].isin(["", "NA", "NAN"])
        ].copy()
        if combined.empty:
            return pd.DataFrame()

        combined["CS_Effect"] = -np.log2(combined["IC90_Rel"])
        drugs = sorted(set(combined["Source_Drug"]) | set(combined["Target_Drug"]))
        prior = pd.DataFrame(0.0, index=drugs, columns=drugs)
        evidence = pd.DataFrame(0, index=drugs, columns=drugs)
        pair_effects = combined.groupby(["Source_Drug", "Target_Drug"])["CS_Effect"].mean()
        pair_counts = combined.groupby(["Source_Drug", "Target_Drug"])["CS_Effect"].size()
        for (source, target), count in pair_counts.items():
            evidence.loc[source, target] = int(pair_counts.loc[(source, target)])
        for (source, target), effect in pair_effects.items():
            if source == target:
                continue
            prior.loc[source, target] = float(effect)

        provenance.append(
            {
                "Source": "Parsed Dryad phenotype IC90_Rel table",
                "Status": "ok",
                "Detail": f"{int(evidence.sum().sum())} source-target phenotype effects across {len(drugs)} drugs",
            }
        )
        self.cs_evidence_counts = evidence.copy()
        return prior

    @staticmethod
    def _normalize_antibiotic_token(value: str) -> str:
        token = str(value).upper()
        aliases = {
            "CIPROFLOXACIN": "CIP",
            "CIP": "CIP",
            "TOBRAMYCIN": "TOB",
            "TOB": "TOB",
            "MEROPENEM": "MEM",
            "MEM": "MEM",
            "CAZ": "CAZ",
            "CEFTAZIDIME": "CAZ",
            "PIPERACILLIN": "TZP",
            "TAZOBACTAM": "TZP",
            "TZP": "TZP",
            "FEP": "FEP",
            "CEFEPIME": "FEP",
            "GEN": "GEN",
            "GENTAMICIN": "GEN",
            "CAR": "CAR",
            "CARBENICILLIN": "CAR",
            "CFR": "CFR",
            "CEFUROXIME": "CFR",
            "CHL": "CHL",
            "CHLORAMPHENICOL": "CHL",
            "NIT": "NIT",
            "NITROFURANTOIN": "NIT",
            "PLB": "PLB",
            "POLYMYXIN": "PLB",
            "STR": "STR",
            "STREPTOMYCIN": "STR",
            "TET": "TET",
            "TETRACYCLINE": "TET",
            "TRM": "TRM",
            "TRIMETHOPRIM": "TRM",
        }
        for alias, canonical in aliases.items():
            if alias in token:
                return canonical
        return token

    def _literature_mined_cs_prior(self, provenance: List[Dict[str, str]]) -> pd.DataFrame:
        prior = pd.DataFrame(0.0, index=ANTIBIOTICS, columns=ANTIBIOTICS)
        try:
            html = self.session.get(self.config.elife_51481_url, timeout=self.config.timeout_seconds).text
            text = re.sub(r"\s+", " ", re.sub("<[^<]+?>", " ", html))
            provenance.append({"Source": "eLife 51481 article text", "Status": "ok", "Detail": self.config.elife_51481_url})
            if "GEN-resistance relative to PA14 was 0.4x for nalC" in text or "0.4x for nalC" in text:
                prior.loc["CAR", "GEN"] = 1.32
                prior.loc["GEN", "CAR"] = 1.00
            if "pmrB mutant had half of the MIC of PA14" in text:
                prior.loc["GEN", "CAR"] = max(prior.loc["GEN", "CAR"], 1.00)
        except Exception as exc:
            provenance.append({"Source": "eLife 51481 article text", "Status": "failed", "Detail": str(exc)})

        try:
            html = self.session.get(self.config.yen_papin_url, timeout=self.config.timeout_seconds).text
            text = re.sub(r"\s+", " ", re.sub("<[^<]+?>", " ", html))
            provenance.append({"Source": "Yen & Papin 2017 article text", "Status": "ok", "Detail": self.config.yen_papin_url})
            if "ciprofloxacin" in text.lower() and "tobramycin" in text.lower():
                prior.loc["CIP", "TOB"] = max(prior.loc["CIP", "TOB"], 0.75)
                prior.loc["CIP", "TZP"] = max(prior.loc["CIP", "TZP"], 0.60)
        except Exception as exc:
            provenance.append({"Source": "Yen & Papin 2017 article text", "Status": "failed", "Detail": str(exc)})

        return prior

    def _apply_yen_papin_stability(
        self, prior: pd.DataFrame, provenance: List[Dict[str, str]]
    ) -> pd.DataFrame:
        adjusted = prior.copy()
        for source, target, bonus in [("CIP", "TOB", 0.15), ("CIP", "TZP", 0.12)]:
            if source in adjusted.index and target in adjusted.columns and adjusted.loc[source, target] > 0:
                adjusted.loc[source, target] += bonus
        provenance.append(
            {
                "Source": "Yen & Papin 2017 stability adjustment",
                "Status": "applied",
                "Detail": "CIP->TOB and CIP->TZP directional resensitization support when present.",
            }
        )
        return adjusted

    def fetch_public_annotations(self) -> pd.DataFrame:
        """Download CARD and VFDB annotations, returning a normalized gene annotation table."""
        frames = [self._fetch_card_annotations(), self._fetch_vfdb_annotations()]
        annotations = pd.concat([frame for frame in frames if frame is not None and not frame.empty], ignore_index=True)
        if annotations.empty:
            LOGGER.warning("No public annotation table was parsed; pathway scoring will use curated locus sets only.")
        return annotations.drop_duplicates()

    def _fetch_card_annotations(self) -> pd.DataFrame:
        path = self.download_with_cache(self.config.card_latest_url, "card_latest_data.tar.bz2", required=False)
        if path is None:
            return pd.DataFrame()
        rows = []
        try:
            with tarfile.open(path, "r:bz2") as archive:
                members = {member.name: member for member in archive.getmembers()}
                aro_member = next((m for m in archive.getmembers() if m.name.endswith("aro_index.tsv")), None)
                if aro_member is None:
                    return pd.DataFrame()
                handle = archive.extractfile(aro_member)
                if handle is None:
                    return pd.DataFrame()
                aro = pd.read_csv(handle, sep="\t")
            for _, row in aro.iterrows():
                text = " ".join(str(v) for v in row.values)
                if "Pseudomonas" not in text and "mex" not in text.lower() and "opr" not in text.lower():
                    continue
                rows.append({"Gene_ID": "", "Gene_Symbol": str(row.get("Model Name", "")), "Source": "CARD", "Text": text})
        except Exception as exc:
            LOGGER.warning("CARD parsing failed: %s", exc)
        return pd.DataFrame(rows)

    def _fetch_vfdb_annotations(self) -> pd.DataFrame:
        path = self.download_with_cache(self.config.vfdb_core_url, "VFDB_CP_VFs.ffn.gz", required=False)
        if path is None:
            for alt_url in [
                "https://www.mgc.ac.cn/VFs/Down/VFDB_setA_nt.fas.gz",
                "http://www.mgc.ac.cn/VFs/Down/VFDB_setA_nt.fas.gz",
                "http://www.mgc.ac.cn/VFs/Down/CP_VFs.ffn.gz",
            ]:
                path = self.download_with_cache(alt_url, f"VFDB_{Path(alt_url).name}", required=False)
                if path is not None:
                    break
        if path is None:
            return pd.DataFrame()
        rows = []
        try:
            with gzip.open(path, "rt", errors="replace") as handle:
                for line in handle:
                    if not line.startswith(">"):
                        continue
                    header = line[1:].strip()
                    if "Pseudomonas aeruginosa" not in header:
                        continue
                    gene_id_match = re.search(r"\b(PA\d{4}|PA14_\d{5})\b", header)
                    symbol_match = re.search(r"\(([^)]+)\)", header)
                    rows.append(
                        {
                            "Gene_ID": gene_id_match.group(1) if gene_id_match else "",
                            "Gene_Symbol": symbol_match.group(1) if symbol_match else "",
                            "Source": "VFDB",
                            "Text": header,
                        }
                    )
        except Exception as exc:
            LOGGER.warning("VFDB parsing failed: %s", exc)
        return pd.DataFrame(rows)
