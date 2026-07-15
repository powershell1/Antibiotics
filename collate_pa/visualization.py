"""Publication-grade model-comparison and CS-network figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import calibration_curve

from ._mpl_bootstrap import plt
from .constants import (
    JOURNAL_AXIS,
    JOURNAL_GRID,
    JOURNAL_INACTIVE_TEXT,
    JOURNAL_LIGHT_SLATE,
    JOURNAL_NAVY,
    JOURNAL_SLATE,
    JOURNAL_TEXT,
    JOURNAL_WARNING,
    JOURNAL_WARNING_DARK,
    MODEL_COLOR_MAP,
    PATHWAYS,
)
from .evaluation import LOSOEvaluator
from .model import TrajectoryModeler
from .network import CSNetworkMapper


class AcademicVisualizer:
    """Publication-grade model-comparison and CS-network figure."""

    MODEL_COLORS = {
        LOSOEvaluator.MODEL_SSGSEA: JOURNAL_NAVY,
        LOSOEvaluator.MODEL_PCA: JOURNAL_SLATE,
    }

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._apply_journal_theme()

    @staticmethod
    def _apply_journal_theme() -> None:
        sns.set_theme(style="whitegrid", context="paper")
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                "axes.edgecolor": JOURNAL_AXIS,
                "axes.linewidth": 0.8,
                "axes.labelcolor": JOURNAL_TEXT,
                "axes.titlecolor": JOURNAL_TEXT,
                "axes.titlesize": 13,
                "axes.labelsize": 11,
                "xtick.color": "#4A5568",
                "ytick.color": "#4A5568",
                "xtick.major.width": 0.7,
                "ytick.major.width": 0.7,
                "grid.color": JOURNAL_GRID,
                "grid.linestyle": "--",
                "grid.linewidth": 0.55,
                "grid.alpha": 0.85,
                "legend.frameon": False,
                "legend.fontsize": 8.5,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
                "figure.facecolor": "white",
                "axes.facecolor": "white",
            }
        )

    @staticmethod
    def _style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
        ax.grid(True, axis=grid_axis, color=JOURNAL_GRID, linestyle="--", linewidth=0.55, alpha=0.85)
        sns.despine(ax=ax, top=True, right=True)
        ax.spines["left"].set_color(JOURNAL_AXIS)
        ax.spines["bottom"].set_color(JOURNAL_AXIS)
        ax.tick_params(colors="#4A5568", labelsize=9.5, width=0.7)

    def plot(
        self,
        metrics: pd.DataFrame,
        predictions: pd.DataFrame,
        curves: Dict[str, Dict[str, Dict[str, np.ndarray]]],
        cs_graph: nx.DiGraph,
        cr_graph: nx.DiGraph,
    ) -> Path:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), dpi=300)
        self._plot_roc(axes[0, 0], metrics, curves["roc"])
        self._plot_pr(axes[0, 1], metrics, curves["pr"])
        self._plot_c_index_bar(axes[0, 2], metrics)
        self._plot_calibration(axes[1, 0], metrics, predictions)
        self._plot_brier_summary(axes[1, 1], metrics)
        CSNetworkMapper.plot_graph(cs_graph, axes[1, 2], kind="cs")
        for ax in axes.flat:
            ax.tick_params(labelsize=10)
        plt.tight_layout()
        output = self.output_dir / "collate_pa_real_multipanel.png"
        fig.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(fig)
        self.plot_evaluation_panel_files(metrics, predictions, curves)
        self.plot_network_comparison_file(cs_graph, cr_graph)
        self.plot_full_network_file(cs_graph, cr_graph, kind="cs")
        self.plot_full_network_file(cs_graph, cr_graph, kind="cr")
        return output

    def plot_evaluation_panel_files(
        self,
        metrics: pd.DataFrame,
        predictions: pd.DataFrame,
        curves: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    ) -> List[Path]:
        output_dir = self.output_dir / "paper_evaluation_panels"
        output_dir.mkdir(parents=True, exist_ok=True)
        panels = [
            ("evaluation_roc_curves", lambda ax: self._plot_roc(ax, metrics, curves["roc"])),
            ("evaluation_precision_recall_curves", lambda ax: self._plot_pr(ax, metrics, curves["pr"])),
            ("evaluation_harrell_c_index", lambda ax: self._plot_c_index_bar(ax, metrics)),
            ("evaluation_calibration", lambda ax: self._plot_calibration(ax, metrics, predictions)),
            ("evaluation_brier_score", lambda ax: self._plot_brier_summary(ax, metrics)),
        ]
        outputs: List[Path] = []
        for stem, plotter in panels:
            fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=600)
            plotter(ax)
            ax.tick_params(labelsize=10)
            fig.tight_layout(pad=0.35)
            base = output_dir / stem
            for suffix in [".png", ".pdf", ".svg"]:
                path = base.with_suffix(suffix)
                save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
                if suffix == ".png":
                    save_kwargs["dpi"] = 600
                fig.savefig(path, **save_kwargs)
                outputs.append(path)
            plt.close(fig)
        return outputs

    def plot_network_comparison_file(self, cs_graph: nx.DiGraph, cr_graph: nx.DiGraph) -> List[Path]:
        outputs: List[Path] = []
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2), dpi=600)
        CSNetworkMapper.plot_graph(cs_graph, axes[0], kind="cs")
        CSNetworkMapper.plot_graph(cr_graph, axes[1], kind="cr")
        fig.tight_layout(pad=0.35)
        base = self.output_dir / "cs_cr_network_comparison"
        for suffix in [".png", ".pdf", ".svg"]:
            path = base.with_suffix(suffix)
            save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
            if suffix == ".png":
                save_kwargs["dpi"] = 600
            fig.savefig(path, **save_kwargs)
            outputs.append(path)
        plt.close(fig)
        return outputs

    def plot_full_network_file(self, cs_graph: nx.DiGraph, cr_graph: nx.DiGraph, kind: str = "cs") -> List[Path]:
        outputs: List[Path] = []
        graph = cr_graph if kind == "cr" else cs_graph
        fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=600)
        CSNetworkMapper.plot_graph(graph, ax, kind=kind)
        fig.tight_layout(pad=0.35)
        base = self.output_dir / (
            "cross_resistance_dangerous_sequences_network"
            if kind == "cr"
            else "collateral_sensitivity_full_network"
        )
        for suffix in [".png", ".pdf", ".svg"]:
            path = base.with_suffix(suffix)
            save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
            if suffix == ".png":
                save_kwargs["dpi"] = 600
            fig.savefig(path, **save_kwargs)
            outputs.append(path)
        plt.close(fig)
        return outputs

    def plot_interpretability_figures(
        self,
        prior_matrix: pd.DataFrame,
        evidence_counts: pd.DataFrame,
        ranking: pd.DataFrame,
        dangerous_sequences: pd.DataFrame,
        analysis: pd.DataFrame,
        predictions: pd.DataFrame,
        model: TrajectoryModeler,
    ) -> List[Path]:
        output_dir = self.output_dir / "paper_interpretability_panels"
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs: List[Path] = []

        outputs.extend(
            self._save_figure(
                output_dir / "cs_cr_pairwise_heatmap",
                lambda fig, ax: self._plot_cs_cr_heatmap(ax, prior_matrix),
                figsize=(7.2, 6.2),
            )
        )
        outputs.extend(
            self._save_figure(
                output_dir / "assay_pair_coverage_heatmap",
                lambda fig, ax: self._plot_assay_pair_coverage_heatmap(ax, evidence_counts),
                figsize=(7.2, 6.2),
            )
        )
        outputs.extend(
            self._save_figure(
                output_dir / "top_recommended_vs_avoid_sequences",
                lambda fig, axes: self._plot_top_sequence_bars(axes, ranking, dangerous_sequences),
                figsize=(10.4, 4.8),
                ncols=2,
            )
        )
        outputs.extend(
            self._save_figure(
                output_dir / "pathway_model_signal",
                lambda fig, ax: self._plot_pathway_signal(ax, analysis, model),
                figsize=(6.8, 4.8),
            )
        )
        outputs.extend(
            self._save_figure(
                output_dir / "prediction_probability_distribution",
                lambda fig, ax: self._plot_prediction_distribution(ax, predictions),
                figsize=(7.2, 5.0),
            )
        )
        return outputs

    def _save_figure(
        self,
        base: Path,
        plotter,
        figsize: Tuple[float, float],
        ncols: int = 1,
    ) -> List[Path]:
        outputs: List[Path] = []
        if ncols == 1:
            fig, ax = plt.subplots(figsize=figsize, dpi=600)
            plotter(fig, ax)
        else:
            fig, axes = plt.subplots(1, ncols, figsize=figsize, dpi=600)
            plotter(fig, np.atleast_1d(axes))
        fig.tight_layout(pad=0.35)
        for suffix in [".png", ".pdf", ".svg"]:
            path = base.with_suffix(suffix)
            save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
            if suffix == ".png":
                save_kwargs["dpi"] = 600
            fig.savefig(path, **save_kwargs)
            outputs.append(path)
        plt.close(fig)
        return outputs

    @staticmethod
    def _plot_cs_cr_heatmap(ax: plt.Axes, prior_matrix: pd.DataFrame) -> None:
        matrix = prior_matrix.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        limit = max(float(np.nanmax(np.abs(matrix.to_numpy()))), 0.1)
        cmap = LinearSegmentedColormap.from_list(
            "cs_cr_diverging",
            [JOURNAL_WARNING_DARK, "#FFFFFF", JOURNAL_NAVY],
            N=256,
        )
        sns.heatmap(
            matrix,
            ax=ax,
            cmap=cmap,
            center=0,
            vmin=-limit,
            vmax=limit,
            square=True,
            linewidths=0.7,
            linecolor="#F7FAFC",
            annot=True,
            fmt=".2f",
            annot_kws={"fontsize": 7.5, "color": JOURNAL_TEXT},
            cbar_kws={"label": "CS effect (+ recommended, - avoid)", "shrink": 0.78},
        )
        ax.set_title("Pairwise CS / Cross-Resistance Landscape", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Second / assay drug", fontsize=10.5)
        ax.set_ylabel("First / selection drug", fontsize=10.5)
        ax.tick_params(axis="x", rotation=45, labelsize=9)
        ax.tick_params(axis="y", rotation=0, labelsize=9)

    @staticmethod
    def _plot_assay_pair_coverage_heatmap(ax: plt.Axes, evidence_counts: pd.DataFrame) -> None:
        if evidence_counts.empty:
            ax.text(0.5, 0.5, "No assay-pair coverage counts available", ha="center", va="center", color=JOURNAL_INACTIVE_TEXT)
            ax.axis("off")
            return
        matrix = evidence_counts.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
        sns.heatmap(
            matrix,
            ax=ax,
            cmap=LinearSegmentedColormap.from_list("coverage_blues", ["#F7FAFC", "#BEE3F8", JOURNAL_NAVY], N=256),
            square=True,
            linewidths=0.7,
            linecolor="#F7FAFC",
            annot=True,
            fmt="d",
            annot_kws={"fontsize": 7.5, "color": JOURNAL_TEXT},
            cbar_kws={"label": "Assay datapoints per directed pair", "shrink": 0.78},
        )
        ax.set_title("Assay Pair Coverage Matrix", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Second / assay drug", fontsize=10.5)
        ax.set_ylabel("First / selection drug", fontsize=10.5)
        ax.tick_params(axis="x", rotation=45, labelsize=9)
        ax.tick_params(axis="y", rotation=0, labelsize=9)

    @staticmethod
    def _plot_top_sequence_bars(
        axes: np.ndarray,
        ranking: pd.DataFrame,
        dangerous_sequences: pd.DataFrame,
        top_n: int = 8,
    ) -> None:
        recommended = (
            ranking.loc[ranking["CS_Effect_Size"].astype(float) > 0, ["Sequence", "CS_Effect_Size"]]
            .head(top_n)
            .copy()
        )
        recommended["CS_Effect_Size"] = recommended["CS_Effect_Size"].astype(float)
        avoid = dangerous_sequences.head(top_n).copy()
        if not avoid.empty:
            avoid["Sequence"] = avoid["Source_Drug"].astype(str) + "->" + avoid["Target_Drug"].astype(str)
            avoid["Cross_Resistance_Magnitude"] = avoid["Cross_Resistance_Magnitude"].astype(float)

        ax = axes[0]
        if recommended.empty:
            ax.text(0.5, 0.5, "No recommended CS sequences", ha="center", va="center", color=JOURNAL_INACTIVE_TEXT)
            ax.axis("off")
        else:
            plot_frame = recommended.sort_values("CS_Effect_Size", ascending=True)
            sns.barplot(data=plot_frame, x="CS_Effect_Size", y="Sequence", color=JOURNAL_NAVY, ax=ax)
            ax.set_title("Top Recommended Sequences", fontsize=13, fontweight="bold", pad=8)
            ax.set_xlabel("Collateral-sensitivity effect", fontsize=10.5)
            ax.set_ylabel("")
            AcademicVisualizer._style_axis(ax, grid_axis="x")

        ax = axes[1]
        if avoid.empty:
            ax.text(0.5, 0.5, "No dangerous CR sequences", ha="center", va="center", color=JOURNAL_INACTIVE_TEXT)
            ax.axis("off")
        else:
            plot_frame = avoid.sort_values("Cross_Resistance_Magnitude", ascending=True)
            sns.barplot(data=plot_frame, x="Cross_Resistance_Magnitude", y="Sequence", color=JOURNAL_WARNING, ax=ax)
            ax.set_title("Sequences to Avoid", fontsize=13, fontweight="bold", pad=8)
            ax.set_xlabel("Cross-resistance magnitude", fontsize=10.5)
            ax.set_ylabel("")
            AcademicVisualizer._style_axis(ax, grid_axis="x")

    @staticmethod
    def _plot_pathway_signal(ax: plt.Axes, analysis: pd.DataFrame, model: TrajectoryModeler) -> None:
        importance = pd.Series(dtype=float)
        if hasattr(model.model, "feature_importances_") and len(getattr(model.model, "feature_importances_", [])):
            raw = pd.Series(model.model.feature_importances_, index=model.columns_, dtype=float)
            importance = raw.reindex(PATHWAYS).fillna(0.0)
        if importance.empty or float(importance.abs().sum()) == 0.0:
            pathway_frame = analysis.reindex(columns=PATHWAYS + ["Transition_Probability"]).apply(pd.to_numeric, errors="coerce")
            importance = pathway_frame[PATHWAYS].corrwith(
                pathway_frame["Transition_Probability"], method="spearman"
            ).fillna(0.0)

        plot_frame = (
            importance.rename("Signal")
            .reset_index()
            .rename(columns={"index": "Pathway"})
            .sort_values("Signal", key=lambda series: series.abs(), ascending=True)
        )
        colors = [JOURNAL_NAVY if value >= 0 else JOURNAL_WARNING for value in plot_frame["Signal"]]
        ax.barh(plot_frame["Pathway"], plot_frame["Signal"], color=colors, alpha=0.95)
        ax.axvline(0, color=JOURNAL_LIGHT_SLATE, linestyle="--", linewidth=0.9)
        ax.set_title("Pathway Model Signal", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Feature importance or Spearman signal", fontsize=10.5)
        ax.set_ylabel("")
        AcademicVisualizer._style_axis(ax, grid_axis="x")

    @staticmethod
    def _plot_prediction_distribution(ax: plt.Axes, predictions: pd.DataFrame) -> None:
        plot_frame = predictions[["Observed", "Predicted_Probability", "Model"]].copy()
        plot_frame["Predicted_Probability"] = pd.to_numeric(plot_frame["Predicted_Probability"], errors="coerce")
        plot_frame["Observed_Label"] = plot_frame["Observed"].astype(int).map({0: "No transition", 1: "Transition"})
        palette = MODEL_COLOR_MAP
        sns.violinplot(
            data=plot_frame,
            x="Observed_Label",
            y="Predicted_Probability",
            hue="Model",
            palette=palette,
            inner=None,
            cut=0,
            linewidth=0,
            alpha=0.25,
            ax=ax,
        )
        sns.boxplot(
            data=plot_frame,
            x="Observed_Label",
            y="Predicted_Probability",
            hue="Model",
            palette=palette,
            width=0.24,
            showcaps=False,
            showfliers=False,
            boxprops={"alpha": 0.65, "edgecolor": "none"},
            whiskerprops={"linewidth": 0.8, "color": JOURNAL_AXIS},
            medianprops={"linewidth": 1.1, "color": "white"},
            dodge=True,
            ax=ax,
        )
        sns.stripplot(
            data=plot_frame,
            x="Observed_Label",
            y="Predicted_Probability",
            hue="Model",
            dodge=True,
            palette=palette,
            size=2.2,
            alpha=0.30,
            linewidth=0,
            ax=ax,
        )
        handles, labels = ax.get_legend_handles_labels()
        dedup = dict(zip(labels, handles))
        ax.legend(dedup.values(), dedup.keys(), frameon=False, fontsize=8.2, loc="upper left")
        ax.set_title("Predicted Transition Probability Distribution", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Predicted 7-day transition probability", fontsize=10.5)
        ax.set_ylim(-0.02, 1.02)
        AcademicVisualizer._style_axis(ax, grid_axis="y")

    def plot_source_network_files(self, graph: nx.DiGraph) -> List[Path]:
        output_dir = self.output_dir / "paper_network_panels"
        output_dir.mkdir(parents=True, exist_ok=True)
        max_weight = max([data["weight"] for _, _, data in graph.edges(data=True)] or [1.0])
        outputs: List[Path] = []
        for source in graph.nodes:
            fig, ax = plt.subplots(figsize=(3.35, 2.75), dpi=600)
            CSNetworkMapper.plot_source_graph(graph, source, ax, max_weight=max_weight, compact=False)
            fig.tight_layout(pad=0.35)
            base = output_dir / f"cs_network_{source}"
            for suffix in [".png", ".pdf", ".svg"]:
                path = base.with_suffix(suffix)
                save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
                if suffix == ".png":
                    save_kwargs["dpi"] = 600
                fig.savefig(path, **save_kwargs)
                outputs.append(path)
            plt.close(fig)
        return outputs

    def _plot_roc(
        self, ax: plt.Axes, metrics: pd.DataFrame, roc: Dict[str, Dict[str, np.ndarray]]
    ) -> None:
        for model_name, curve in roc.items():
            x = curve["x"]
            y = curve["y"]
            mean = np.nanmean(y, axis=0)
            sd = np.nanstd(y, axis=0)
            label = self._pooled_label(metrics, model_name, "Pooled_OutOfFold_ROC_AUC", "ROC-AUC")
            color = self.MODEL_COLORS.get(model_name, "#555555")
            linewidth = 2.7 if color == JOURNAL_NAVY else 2.1
            alpha = 0.18 if color == JOURNAL_NAVY else 0.12
            ax.plot(x, mean, color=color, linewidth=linewidth, label=label, solid_capstyle="round", zorder=3)
            ax.fill_between(
                x,
                np.maximum(mean - sd, 0),
                np.minimum(mean + sd, 1),
                color=color,
                alpha=alpha,
                zorder=2,
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color=JOURNAL_LIGHT_SLATE, linewidth=0.9, zorder=1)
        ax.set_title("LOSO ROC Curves", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("False Positive Rate", fontsize=11)
        ax.set_ylabel("True Positive Rate", fontsize=11)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right", handlelength=2.8)
        self._style_axis(ax)

    def _plot_pr(
        self, ax: plt.Axes, metrics: pd.DataFrame, pr: Dict[str, Dict[str, np.ndarray]]
    ) -> None:
        for model_name, curve in pr.items():
            x = curve["x"]
            y = curve["y"]
            mean = np.nanmean(y, axis=0)
            sd = np.nanstd(y, axis=0)
            label = self._pooled_label(metrics, model_name, "Pooled_OutOfFold_PR_AUC", "PR-AUC")
            color = self.MODEL_COLORS.get(model_name, "#555555")
            linewidth = 2.7 if color == JOURNAL_NAVY else 2.1
            alpha = 0.18 if color == JOURNAL_NAVY else 0.12
            ax.plot(x, mean, color=color, linewidth=linewidth, label=label, solid_capstyle="round", zorder=3)
            ax.fill_between(
                x,
                np.maximum(mean - sd, 0),
                np.minimum(mean + sd, 1),
                color=color,
                alpha=alpha,
                zorder=2,
            )
        ax.set_title("LOSO Precision-Recall Curves", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Recall", fontsize=11)
        ax.set_ylabel("Precision", fontsize=11)
        ax.set_ylim(0, 1.04)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left", handlelength=2.8)
        self._style_axis(ax)

    @staticmethod
    def _plot_c_index_bar(ax: plt.Axes, metrics: pd.DataFrame) -> None:
        plot_frame = metrics[["Model", "Held_Out_Group", "Harrell_C_Index"]].dropna()
        sns.barplot(
            data=plot_frame,
            x="Model",
            y="Harrell_C_Index",
            hue="Model",
            palette=MODEL_COLOR_MAP,
            errorbar="sd",
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=plot_frame,
            x="Model",
            y="Harrell_C_Index",
            color=JOURNAL_TEXT,
            alpha=0.45,
            size=3.8,
            jitter=0.18,
            ax=ax,
        )
        ax.axhline(0.5, linestyle="--", color=JOURNAL_LIGHT_SLATE, linewidth=0.9)
        ax.set_title("Harrell's C-index by LOSO Fold", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("C-index", fontsize=11)
        ax.set_ylim(0, 1.02)
        ax.tick_params(axis="x", rotation=18)
        AcademicVisualizer._style_axis(ax, grid_axis="y")

    @staticmethod
    def _plot_calibration(ax: plt.Axes, metrics: pd.DataFrame, predictions: pd.DataFrame) -> None:
        ax.plot([0, 1], [0, 1], linestyle="--", color=JOURNAL_LIGHT_SLATE, linewidth=0.9, label="Ideal", zorder=1)
        for model_name, subset in predictions.groupby("Model"):
            if subset["Observed"].nunique() < 2:
                continue
            observed, predicted = calibration_curve(
                subset["Observed"], subset["Predicted_Probability"], n_bins=6, strategy="quantile"
            )
            brier = metrics.loc[metrics["Model"].eq(model_name), "Brier_Score"].mean()
            color = MODEL_COLOR_MAP.get(model_name, JOURNAL_SLATE)
            linewidth = 2.5 if color == JOURNAL_NAVY else 2.0
            ax.plot(
                predicted,
                observed,
                marker="o",
                markersize=4.8,
                linewidth=linewidth,
                color=color,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.1,
                label=f"{model_name} Brier={brier:.3f}",
                zorder=3,
            )
        ax.set_title("Fixed-Horizon Calibration", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Predicted 7-day Transition Probability", fontsize=11)
        ax.set_ylabel("Observed Probability", fontsize=11)
        ax.legend(frameon=False, fontsize=8.2, loc="upper left")
        AcademicVisualizer._style_axis(ax)

    @staticmethod
    def _plot_brier_summary(ax: plt.Axes, metrics: pd.DataFrame) -> None:
        summary = (
            metrics.groupby("Model", as_index=False)
            .agg(
                Mean_Brier=("Brier_Score", "mean"),
                SD_Brier=("Brier_Score", "std"),
                Mean_ROC_AUC=("ROC_AUC", "mean"),
                Mean_PR_AUC=("PR_AUC", "mean"),
            )
            .sort_values("Mean_Brier", ascending=True)
        )
        sns.barplot(
            data=summary,
            x="Model",
            y="Mean_Brier",
            hue="Model",
            palette=MODEL_COLOR_MAP,
            legend=False,
            ax=ax,
        )
        for idx, row in summary.reset_index(drop=True).iterrows():
            ax.text(
                idx,
                row["Mean_Brier"],
                f"ROC={row['Mean_ROC_AUC']:.2f}\nPR={row['Mean_PR_AUC']:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=JOURNAL_TEXT,
            )
        ax.set_title("Post-Calibration Brier Score", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Mean Brier Score", fontsize=11)
        ax.tick_params(axis="x", rotation=18)
        AcademicVisualizer._style_axis(ax, grid_axis="y")

    @staticmethod
    def _pooled_label(metrics: pd.DataFrame, model_name: str, column: str, metric_name: str) -> str:
        values = metrics.loc[metrics["Model"].eq(model_name), column].dropna()
        if values.empty:
            return f"{model_name} {metric_name}=NA"
        return f"{model_name} {metric_name}={values.iloc[0]:.2f}"
