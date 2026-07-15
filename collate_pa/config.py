"""Pipeline configuration and error types."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RealPipelineConfig:
    """Configuration for real-data downloads, caching, and outputs."""

    data_dir: Path = Path("data")
    output_dir: Path = Path("collate_pa_real_outputs")
    timeout_seconds: int = 45
    resistance_horizon_days: float = 7.0
    min_genes_per_pathway: int = 2

    gse123544_url: str = (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE123nnn/GSE123544/suppl/"
        "GSE123544_ProcessedDataMatrix_clinical_isolates.xlsx"
    )
    gse120602_raw_url: str = (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120602/suppl/"
        "GSE120602_RAW.tar"
    )
    card_latest_url: str = "https://card.mcmaster.ca/latest/data"
    vfdb_core_url: str = "http://www.mgc.ac.cn/VFs/Down/CP_VFs.ffn.gz"
    dryad_dataset_api: str = "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.6m905qg16"
    elife_51481_url: str = "https://elifesciences.org/articles/51481"
    yen_papin_url: str = "https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.2001586"


class DownloadError(RuntimeError):
    """Raised when a required resource cannot be downloaded or parsed."""
