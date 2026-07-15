"""Build and plot collateral-sensitivity and cross-resistance directed graphs."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from ._mpl_bootstrap import plt
from .constants import (
    ANTIBIOTIC_NAMES,
    JOURNAL_BLUE,
    JOURNAL_INACTIVE,
    JOURNAL_INACTIVE_TEXT,
    JOURNAL_LIGHT_SLATE,
    JOURNAL_NAVY,
    JOURNAL_TEXT,
    JOURNAL_WARNING,
    JOURNAL_WARNING_DARK,
)


class CSNetworkMapper:
    """Build and plot collateral-sensitivity and cross-resistance directed graphs."""

    def __init__(self, prior_matrix: pd.DataFrame) -> None:
        self.prior_matrix = prior_matrix
        self.antibiotics = list(prior_matrix.index)

    def build_graphs(self) -> Tuple[nx.DiGraph, nx.DiGraph]:
        cs_graph = nx.DiGraph()
        cr_graph = nx.DiGraph()
        for antibiotic in self.antibiotics:
            label = ANTIBIOTIC_NAMES.get(antibiotic, antibiotic)
            cs_graph.add_node(antibiotic, label=label)
            cr_graph.add_node(antibiotic, label=label)
        values = self.prior_matrix.to_numpy()
        max_effect = max(float(np.nanmax(np.abs(values))), 1.0)
        for source in self.antibiotics:
            for target in self.antibiotics:
                if source == target:
                    continue
                effect = float(self.prior_matrix.loc[source, target])
                if effect > 0:
                    cs_graph.add_edge(source, target, weight=effect / max_effect, effect=effect)
                elif effect < 0:
                    magnitude = abs(effect)
                    cr_graph.add_edge(source, target, weight=magnitude / max_effect, effect=effect, magnitude=magnitude)
        return cs_graph, cr_graph

    def build_graph(self) -> nx.DiGraph:
        cs_graph, _ = self.build_graphs()
        return cs_graph

    def dangerous_sequences(self) -> pd.DataFrame:
        rows = []
        for source in self.antibiotics:
            for target in self.antibiotics:
                if source == target:
                    continue
                effect = float(self.prior_matrix.loc[source, target])
                if effect < 0:
                    rows.append(
                        {
                            "Source_Drug": source,
                            "Target_Drug": target,
                            "Cross_Resistance_Magnitude": abs(effect),
                        }
                    )
        return (
            pd.DataFrame(rows, columns=["Source_Drug", "Target_Drug", "Cross_Resistance_Magnitude"])
            .sort_values("Cross_Resistance_Magnitude", ascending=False)
            .reset_index(drop=True)
        )

    def sequence_ranking(self) -> pd.DataFrame:
        rows = []
        out_strength = self.prior_matrix.clip(lower=0).sum(axis=1)
        in_rescue = self.prior_matrix.clip(lower=0).sum(axis=0)
        uniform_standard_care_score = 1.0 / max(len(self.antibiotics) - 1, 1)
        for source in self.antibiotics:
            for target in self.antibiotics:
                if source == target:
                    continue
                effect = self.prior_matrix.loc[source, target]
                collate_score = effect + 0.10 * out_strength[source] + 0.05 * in_rescue[target]
                rows.append(
                    {
                        "Sequence": f"{source}->{target}",
                        "First_Drug": source,
                        "Second_Drug": target,
                        "CS_Effect_Size": effect,
                        "COLLATE_PA_CS_Network_Score": collate_score,
                        "Standard_Care_Uniform_Cycling_Score": uniform_standard_care_score,
                        "Delta_vs_Standard_Care": collate_score - uniform_standard_care_score,
                        "Hub_Stability_Score": collate_score,
                    }
                )
        return pd.DataFrame(rows).sort_values("Hub_Stability_Score", ascending=False).reset_index(drop=True)

    @staticmethod
    def plot_graph(graph: nx.DiGraph, ax: plt.Axes, kind: str = "cs") -> None:
        ax.axis("off")
        is_cr = kind == "cr"
        empty_message = "No cross-resistance edges parsed" if is_cr else "No positive CS edges parsed"
        title = (
            "Cross-Resistance Network\n(Dangerous Sequences to Avoid)"
            if is_cr
            else "Collateral Sensitivity Network\n(Recommended Sequences)"
        )
        if graph.number_of_edges() == 0:
            ax.text(
                0.5,
                0.5,
                empty_message,
                ha="center",
                va="center",
                fontsize=12,
                color=JOURNAL_INACTIVE_TEXT,
            )
            ax.set_title(title, fontsize=14, color=JOURNAL_TEXT, pad=10)
            return

        active_nodes = {node for edge in graph.edges for node in edge}
        inactive_nodes = [node for node in graph.nodes if node not in active_nodes]
        active_order = [node for node in graph.nodes if node in active_nodes]
        layout_nodes = active_order + inactive_nodes
        layout_graph = graph.subgraph(layout_nodes).copy()
        pos = nx.circular_layout(layout_graph)
        centrality = nx.degree_centrality(graph)
        edge_weights = [graph.edges[edge]["weight"] for edge in graph.edges]
        active_palette = (
            [JOURNAL_WARNING_DARK, JOURNAL_WARNING, "#C53030", "#742A2A", "#F56565", "#B83280"]
            if is_cr
            else ["#1A365D", "#2B6CB0", "#2C7A7B", "#6B46C1", "#B7791F", "#276749", "#744210"]
        )
        active_colors = {node: active_palette[idx % len(active_palette)] for idx, node in enumerate(active_order)}

        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=inactive_nodes,
            node_size=[1100 + 1800 * centrality[node] for node in inactive_nodes],
            node_color=JOURNAL_INACTIVE,
            edgecolors="#F7FAFC",
            linewidths=1.0,
            ax=ax,
        )
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=active_order,
            node_size=[1400 + 3000 * centrality[node] for node in active_order],
            node_color=[active_colors[node] for node in active_order],
            edgecolors="#FFFFFF",
            linewidths=1.4,
            ax=ax,
        )
        nx.draw_networkx_edges(
            graph,
            pos,
            width=[1.2 + 5.0 * value for value in edge_weights],
            edge_color=[
                active_colors.get(source, JOURNAL_WARNING if is_cr else JOURNAL_BLUE) for source, _ in graph.edges
            ],
            arrows=True,
            arrowstyle="-|>",
            arrowsize=20,
            connectionstyle="arc3,rad=0.2",
            min_source_margin=24,
            min_target_margin=24,
            alpha=0.92,
            ax=ax,
        )
        nx.draw_networkx_labels(
            graph,
            pos,
            labels={node: node for node in active_order},
            font_size=10,
            font_weight="bold",
            font_color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#000000", "ec": "none", "alpha": 0.12},
            ax=ax,
        )
        nx.draw_networkx_labels(
            graph,
            pos,
            labels={node: node for node in inactive_nodes},
            font_size=9,
            font_weight="bold",
            font_color=JOURNAL_INACTIVE_TEXT,
            ax=ax,
        )
        labels = {
            (u, v): f"{d.get('magnitude', d['effect']):.2f}" if is_cr else f"{d['effect']:.2f}"
            for u, v, d in graph.edges(data=True)
        }
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=labels,
            font_size=7,
            font_color=JOURNAL_TEXT,
            label_pos=0.55,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.82},
            ax=ax,
        )
        ax.set_title(title, fontsize=14, color=JOURNAL_TEXT, pad=10)
        ax.axis("off")

    @staticmethod
    def plot_individual_graphs(graph: nx.DiGraph, axes: Iterable[plt.Axes]) -> None:
        max_weight = max([data["weight"] for _, _, data in graph.edges(data=True)] or [1.0])
        for ax, source in zip(axes, graph.nodes):
            CSNetworkMapper.plot_source_graph(graph, source, ax, max_weight=max_weight, compact=True)

    @staticmethod
    def plot_source_graph(
        graph: nx.DiGraph,
        source: str,
        ax: plt.Axes,
        max_weight: Optional[float] = None,
        compact: bool = False,
    ) -> None:
        max_weight = max_weight or max([data["weight"] for _, _, data in graph.edges(data=True)] or [1.0])
        outgoing = list(graph.out_edges(source, data=True))
        nodes = [source] + [target for _, target, _ in outgoing]
        subgraph = nx.DiGraph()
        for node in nodes:
            subgraph.add_node(node)
        subgraph.add_edges_from((source, target, data) for _, target, data in outgoing)

        if outgoing:
            if len(outgoing) == 1 and not compact:
                pos = {source: np.array([-0.45, 0.0]), outgoing[0][1]: np.array([0.45, 0.0])}
            else:
                radius = 0.9 if compact else 0.7
                angles = np.linspace(0, 2 * np.pi, len(outgoing), endpoint=False)
                pos = {source: np.array([0.0, 0.0])}
                for (_, target, _), angle in zip(outgoing, angles):
                    pos[target] = np.array([radius * np.cos(angle), radius * np.sin(angle)])
            widths = [1.2 + 4.2 * data["weight"] / max_weight for _, _, data in outgoing]
            nx.draw_networkx_edges(
                subgraph,
                pos,
                width=widths,
                edge_color=JOURNAL_BLUE,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=16 if compact else 22,
                min_source_margin=12,
                min_target_margin=12,
                alpha=0.90,
                ax=ax,
            )
            labels = {(u, v): f"{data['effect']:.2f}" for u, v, data in outgoing}
            nx.draw_networkx_edge_labels(
                subgraph,
                pos,
                edge_labels=labels,
                font_size=6 if compact else 8,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.72},
                ax=ax,
            )
        else:
            pos = {source: np.array([0.0, 0.0])}
            ax.text(
                0.5,
                0.12,
                "No positive CS edge",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=7 if compact else 9,
                color=JOURNAL_INACTIVE_TEXT,
            )

        node_colors = [
            JOURNAL_NAVY if node == source and outgoing else JOURNAL_INACTIVE if node == source else JOURNAL_LIGHT_SLATE
            for node in subgraph.nodes
        ]
        label_colors = {
            node: "#FFFFFF" if node == source and outgoing else JOURNAL_INACTIVE_TEXT if node == source else JOURNAL_TEXT
            for node in subgraph.nodes
        }
        nx.draw_networkx_nodes(
            subgraph,
            pos,
            node_size=[900 if node == source else 520 for node in subgraph.nodes],
            node_color=node_colors,
            edgecolors="#FFFFFF",
            linewidths=0.8,
            ax=ax,
        )
        for node, color in label_colors.items():
            nx.draw_networkx_labels(
                subgraph,
                pos,
                labels={node: node},
                font_size=8 if compact else 11,
                font_weight="bold",
                font_color=color,
                ax=ax,
            )
        ax.set_title(f"{source} source", fontsize=9 if compact else 10, pad=2, color=JOURNAL_TEXT)
        ax.set_xlim(-1.35 if compact else -0.95, 1.35 if compact else 0.95)
        ax.set_ylim(-1.35 if compact else -0.55, 1.35 if compact else 0.55)
        ax.axis("off")
