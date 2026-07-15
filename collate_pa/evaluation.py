"""Strict Leave-One-Strain-Out evaluation for the survival architectures."""

from __future__ import annotations

import time
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut
from sksurv.metrics import concordance_index_censored

from .constants import LOGGER, PATHWAYS
from .features import PathwayPCATransformer
from .model import TrajectoryModeler


class LOSOEvaluator:
    """
    Strict Leave-One-Strain-Out evaluation for non-linear survival architectures.

    Model A trains GBSA on ssGSEA pathway scores. Model B trains GBSA on
    pathway-level PC1 features generated inside each fold. This compares a
    biologically ranked enrichment representation against a variance-driven
    pathway baseline while maintaining the same non-linear survival estimator.
    """

    MODEL_SSGSEA = "GBSA + ssGSEA"
    MODEL_PCA = "GBSA + Pathway PCA"

    def __init__(self, horizon_days: float) -> None:
        self.horizon_days = horizon_days

    def evaluate(
        self, frame: pd.DataFrame, expression: pd.DataFrame, pathway_genes: Dict[str, List[str]]
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
        groups = frame["Biological_Group"].astype(str)
        if groups.nunique() < 2:
            groups = frame["GEO_Series"].astype(str)

        logo = LeaveOneGroupOut()
        metrics: List[Dict[str, float]] = []
        predictions: List[pd.DataFrame] = []
        roc_curves: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {self.MODEL_SSGSEA: [], self.MODEL_PCA: []}
        pr_curves: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {self.MODEL_SSGSEA: [], self.MODEL_PCA: []}

        for fold, (train_idx, test_idx) in enumerate(logo.split(frame, groups=groups), start=1):
            train = frame.iloc[train_idx].copy()
            test = frame.iloc[test_idx].copy()
            if train["Event_Observed"].nunique() < 2:
                LOGGER.warning("Skipping fold %d because the training set has one event class.", fold)
                continue

            pca_transformer = PathwayPCATransformer(pathway_genes).fit(expression, train["Sample_ID"])
            pca_train = train.merge(pca_transformer.transform(expression, train["Sample_ID"]), on="Sample_ID", how="left")
            pca_test = test.merge(pca_transformer.transform(expression, test["Sample_ID"]), on="Sample_ID", how="left")
            pca_features = [f"{pathway}_PCA_PC1" for pathway in PATHWAYS]

            fold_models: Dict[str, Tuple[TrajectoryModeler, pd.DataFrame, pd.DataFrame]] = {
                self.MODEL_SSGSEA: (
                    TrajectoryModeler(
                        feature_columns=PATHWAYS,
                        model_name=self.MODEL_SSGSEA,
                        include_drug_context=True,
                        horizon_days=self.horizon_days,
                    ).fit(train),
                    train,
                    test,
                ),
                self.MODEL_PCA: (
                    TrajectoryModeler(
                        feature_columns=pca_features,
                        model_name=self.MODEL_PCA,
                        include_drug_context=True,
                        horizon_days=self.horizon_days,
                    ).fit(pca_train),
                    pca_train,
                    pca_test,
                ),
            }

            for model_name, (model, _, model_test) in fold_models.items():
                start = time.perf_counter()
                probability = model.predict_transition_probability(model_test)
                risk = model.predict_risk_score(model_test)
                truth = TrajectoryModeler._fixed_horizon_event(model_test, self.horizon_days)
                predicted = (probability >= 0.5).astype(int)
                tn, fp, fn, tp = self._safe_confusion(truth, predicted)

                fold_predictions = model_test[
                    ["Sample_ID", "Biological_Group", "Drug_Exposed", "Endpoint_Source", "Time_to_Resistance", "Event_Observed"]
                ].copy()
                fold_predictions["Fold"] = fold
                fold_predictions["Model"] = model_name
                fold_predictions["Observed"] = truth
                fold_predictions["Predicted_Probability"] = probability
                fold_predictions["Predicted_Class"] = predicted
                fold_predictions["Risk_Score"] = risk
                predictions.append(fold_predictions)

                roc_auc = roc_auc_score(truth, probability) if np.unique(truth).size == 2 else np.nan
                pr_auc = average_precision_score(truth, probability) if np.unique(truth).size == 2 else np.nan
                c_index = self._safe_c_index(
                    model_test["Time_to_Resistance"], risk, model_test["Event_Observed"]
                )

                if np.unique(truth).size == 2:
                    fpr, tpr, _ = roc_curve(truth, probability)
                    precision, recall, _ = precision_recall_curve(truth, probability)
                    roc_curves[model_name].append((fpr, tpr))
                    pr_curves[model_name].append((recall, precision))

                metrics.append(
                    {
                        "Fold": fold,
                        "Model": model_name,
                        "Held_Out_Group": groups.iloc[test_idx].iloc[0],
                        "N_Test": len(model_test),
                        "Time_to_Result_Sec": time.perf_counter() - start,
                        "Validation_Accuracy": accuracy_score(truth, predicted),
                        "Sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
                        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
                        "Brier_Score": brier_score_loss(truth, probability),
                        "ROC_AUC": roc_auc,
                        "PR_AUC": pr_auc,
                        "Harrell_C_Index": c_index,
                        "False_Susceptible_Rate": fn / (fn + tp) if (fn + tp) else np.nan,
                        "False_Resistant_Rate": fp / (fp + tn) if (fp + tn) else np.nan,
                    }
                )

        if not predictions:
            raise RuntimeError("No LOSO folds were evaluable; check group labels and event distribution.")

        prediction_frame = pd.concat(predictions, ignore_index=True)
        metric_frame = pd.DataFrame(metrics)
        metric_frame = self._add_pooled_metrics(metric_frame, prediction_frame, roc_curves, pr_curves)
        curves = {
            "roc": self._interpolate_curves(roc_curves, curve_type="roc"),
            "pr": self._interpolate_curves(pr_curves, curve_type="pr"),
        }
        return metric_frame, prediction_frame, curves

    def _add_pooled_metrics(
        self,
        metric_frame: pd.DataFrame,
        prediction_frame: pd.DataFrame,
        roc_curves: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
        pr_curves: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    ) -> pd.DataFrame:
        metric_frame = metric_frame.copy()
        for model_name, subset in prediction_frame.groupby("Model"):
            if subset["Observed"].nunique() == 2:
                pooled_roc = roc_auc_score(subset["Observed"], subset["Predicted_Probability"])
                pooled_pr = average_precision_score(subset["Observed"], subset["Predicted_Probability"])
                if not roc_curves[model_name]:
                    roc_curves[model_name].append(roc_curve(subset["Observed"], subset["Predicted_Probability"])[:2])
                    precision, recall, _ = precision_recall_curve(subset["Observed"], subset["Predicted_Probability"])
                    pr_curves[model_name].append((recall, precision))
            else:
                pooled_roc = np.nan
                pooled_pr = np.nan
            pooled_c = self._safe_c_index(
                subset["Time_to_Resistance"], subset["Risk_Score"], subset["Event_Observed"]
            )
            mask = metric_frame["Model"].eq(model_name)
            metric_frame.loc[mask, "Pooled_OutOfFold_ROC_AUC"] = pooled_roc
            metric_frame.loc[mask, "Pooled_OutOfFold_PR_AUC"] = pooled_pr
            metric_frame.loc[mask, "Pooled_OutOfFold_C_Index"] = pooled_c
        return metric_frame

    @staticmethod
    def _safe_confusion(y_true: Iterable[int], y_pred: Iterable[int]) -> Tuple[int, int, int, int]:
        return tuple(int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())

    @staticmethod
    def _safe_c_index(durations: Iterable[float], risk_score: Iterable[float], events: Iterable[int]) -> float:
        try:
            result = concordance_index_censored(
                np.asarray(events).astype(bool),
                np.asarray(durations).astype(float),
                np.asarray(risk_score).astype(float),
            )
            return float(result[0])
        except Exception:
            return float("nan")

    @staticmethod
    def _interpolate_curves(
        curves: Dict[str, List[Tuple[np.ndarray, np.ndarray]]], curve_type: str
    ) -> Dict[str, Dict[str, np.ndarray]]:
        grid = np.linspace(0, 1, 101)
        interpolated: Dict[str, Dict[str, np.ndarray]] = {}
        for model_name, model_curves in curves.items():
            values = []
            for x, y in model_curves:
                order = np.argsort(x)
                values.append(np.interp(grid, np.asarray(x)[order], np.asarray(y)[order]))
            if not values:
                values = [np.zeros_like(grid)]
            interpolated[model_name] = {"x": grid, "y": np.array(values), "type": np.array([curve_type])}
        return interpolated
