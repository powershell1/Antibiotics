"""COLLATE-PA real-data pipeline for Pseudomonas aeruginosa.

Downloads public transcriptomic, collateral-sensitivity, and annotation
resources; engineers biologically informed pathway scores; fits a statistical
trajectory model; and renders publication-ready evaluation/network figures.

The pipeline intentionally avoids deep learning, using transparent feature
aggregation plus gradient-boosted Cox survival modeling. See the individual
modules for details:

  - config           RealPipelineConfig, DownloadError
  - ingest           RealDataIngestor (GEO, Dryad, CARD, VFDB)
  - features         BiologicalFeatureEngineer, PathwayPCATransformer
  - model            TrajectoryModeler (GBSA + Platt calibration)
  - network          CSNetworkMapper (collateral-sensitivity graphs)
  - evaluation       LOSOEvaluator (leave-one-strain-out)
  - visualization    AcademicVisualizer (publication figures)
  - pipeline         CollatePARealPipeline orchestration + main
"""

from __future__ import annotations

from .config import DownloadError, RealPipelineConfig
from .pipeline import CollatePARealPipeline, main

__all__ = ["RealPipelineConfig", "DownloadError", "CollatePARealPipeline", "main"]
