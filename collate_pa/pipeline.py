"""Production-style orchestration for the real-data COLLATE-PA workflow."""

from __future__ import annotations

import json
import logging
from typing import Dict, List

import pandas as pd

from .config import RealPipelineConfig
from .constants import LOGGER, PATHWAYS
from .evaluation import LOSOEvaluator
from .features import BiologicalFeatureEngineer
from .ingest import RealDataIngestor
from .model import TrajectoryModeler
from .network import CSNetworkMapper
from .visualization import AcademicVisualizer


class CollatePARealPipeline:
    """Production-style orchestration for the real-data COLLATE-PA workflow."""

    def __init__(self, config: RealPipelineConfig) -> None:
        self.config = config

    def run(self) -> None:
        ingestor = RealDataIngestor(self.config)
        expression, metadata, gene_map = ingestor.fetch_geo_expression()
        cs_prior, provenance = ingestor.fetch_collateral_sensitivity_data()
        evidence_counts = ingestor.cs_evidence_counts.reindex(index=cs_prior.index, columns=cs_prior.columns).fillna(0).astype(int)
        annotations = ingestor.fetch_public_annotations()

        engineer = BiologicalFeatureEngineer(self.config.min_genes_per_pathway)
        pathway_scores, pathway_genes = engineer.transform(expression, gene_map, annotations)
        analysis = metadata.merge(pathway_scores, on="Sample_ID", how="inner")

        evaluator = LOSOEvaluator(self.config.resistance_horizon_days)
        metrics, predictions, curves = evaluator.evaluate(analysis, expression, pathway_genes)

        model = TrajectoryModeler(
            feature_columns=PATHWAYS,
            model_name=LOSOEvaluator.MODEL_SSGSEA,
            include_drug_context=True,
            horizon_days=self.config.resistance_horizon_days,
        ).fit(analysis)
        analysis["Transition_Probability"] = model.predict_transition_probability(analysis)

        mapper = CSNetworkMapper(cs_prior)
        cs_graph, cr_graph = mapper.build_graphs()
        ranking = mapper.sequence_ranking()
        dangerous_sequences = mapper.dangerous_sequences()
        visualizer = AcademicVisualizer(self.config.output_dir)
        figure = visualizer.plot(metrics, predictions, curves, cs_graph, cr_graph)
        visualizer.plot_interpretability_figures(
            cs_prior, evidence_counts, ranking, dangerous_sequences, analysis, predictions, model
        )

        self._write_outputs(
            expression,
            metadata,
            gene_map,
            annotations,
            pathway_scores,
            pathway_genes,
            cs_prior,
            evidence_counts,
            provenance,
            analysis,
            metrics,
            predictions,
            ranking,
            dangerous_sequences,
        )
        LOGGER.info("Pipeline complete. Figure: %s", figure)
        LOGGER.info("Top CS sequence: %s", ranking.iloc[0]["Sequence"])
        LOGGER.info("Mean LOSO ROC-AUC: %.3f", metrics["ROC_AUC"].mean())

    def _write_outputs(
        self,
        expression: pd.DataFrame,
        metadata: pd.DataFrame,
        gene_map: pd.DataFrame,
        annotations: pd.DataFrame,
        pathway_scores: pd.DataFrame,
        pathway_genes: Dict[str, List[str]],
        cs_prior: pd.DataFrame,
        evidence_counts: pd.DataFrame,
        provenance: pd.DataFrame,
        analysis: pd.DataFrame,
        metrics: pd.DataFrame,
        predictions: pd.DataFrame,
        ranking: pd.DataFrame,
        dangerous_sequences: pd.DataFrame,
    ) -> None:
        out = self.config.output_dir
        expression.to_csv(out / "real_expression_matrix.csv.gz", index=False, compression="gzip")
        metadata.to_csv(out / "real_geo_metadata_with_endpoint.csv", index=False)
        gene_map.to_csv(out / "gene_identifier_map.csv", index=False)
        annotations.to_csv(out / "public_annotation_hits.csv", index=False)
        pathway_scores.to_csv(out / "real_pathway_scores.csv", index=False)
        cs_prior.to_csv(out / "real_cs_prior_matrix.csv")
        evidence_counts.to_csv(out / "assay_pair_evidence_counts.csv")
        provenance.to_csv(out / "data_provenance.csv", index=False)
        analysis.to_csv(out / "analysis_frame.csv", index=False)
        metrics.to_csv(out / "loso_metrics.csv", index=False)
        predictions.to_csv(out / "loso_predictions.csv", index=False)
        ranking.to_csv(out / "cs_sequence_ranking.csv", index=False)
        dangerous_sequences.to_csv(out / "dangerous_sequences_to_avoid.csv", index=False)
        with (out / "pathway_gene_sets.json").open("w", encoding="utf-8") as handle:
            json.dump(pathway_genes, handle, indent=2)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)


def main() -> None:
    configure_logging()
    CollatePARealPipeline(RealPipelineConfig()).run()


if __name__ == "__main__":
    main()
