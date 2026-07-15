"""Gradient Boosting Survival Analysis trajectory model with Platt calibration."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis


class TrajectoryModeler:
    """
    Gradient Boosting Survival Analysis with Platt calibration.

    GBSA optimizes an additive ensemble of shallow regression trees under a Cox
    partial-likelihood loss. This preserves survival-time ordering and censoring
    support while capturing non-linear interactions among pathway activities and
    drug context. A fold-local logistic calibration layer maps GBSA risk scores
    to fixed-horizon transition probabilities, improving Brier-score reliability
    without using deep learning.
    """

    def __init__(
        self,
        feature_columns: List[str],
        model_name: str,
        include_drug_context: bool = True,
        horizon_days: float = 7.0,
        random_state: int = 42,
    ) -> None:
        self.feature_columns = feature_columns
        self.model_name = model_name
        self.include_drug_context = include_drug_context
        self.horizon_days = horizon_days
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = GradientBoostingSurvivalAnalysis(
            loss="coxph",
            learning_rate=0.05,
            n_estimators=250,
            max_depth=2,
            min_samples_leaf=8,
            subsample=0.80,
            random_state=random_state,
        )
        self.calibrator = LogisticRegression(max_iter=1000, solver="lbfgs")
        self.columns_: List[str] = []
        self.scale_columns_: List[str] = []
        self.calibrator_is_fitted_ = False
        self.constant_probability_: Optional[float] = None

    def fit(self, frame: pd.DataFrame) -> "TrajectoryModeler":
        x_train = self._prepare_features(frame, fit=True)
        y_train = self._structured_survival_target(frame)
        self.model.fit(x_train, y_train)

        risk = self.predict_risk_score(frame)
        horizon_truth = self._fixed_horizon_event(frame, self.horizon_days)
        if np.unique(horizon_truth).size == 2:
            self.calibrator.fit(risk.reshape(-1, 1), horizon_truth)
            self.calibrator_is_fitted_ = True
        else:
            self.constant_probability_ = float(np.mean(horizon_truth))
            self.calibrator_is_fitted_ = False
        return self

    def predict_risk_score(self, frame: pd.DataFrame) -> np.ndarray:
        x = self._prepare_features(frame, fit=False)
        return np.asarray(self.model.predict(x), dtype=float).ravel()

    def predict_transition_probability(self, frame: pd.DataFrame) -> np.ndarray:
        risk = self.predict_risk_score(frame)
        if self.calibrator_is_fitted_:
            return self.calibrator.predict_proba(risk.reshape(-1, 1))[:, 1]
        if self.constant_probability_ is not None:
            return np.repeat(self.constant_probability_, len(frame))
        return self._survival_function_probability(frame)

    def _survival_function_probability(self, frame: pd.DataFrame) -> np.ndarray:
        """Fallback probability from GBSA survival functions if calibration is unavailable."""
        x = self._prepare_features(frame, fit=False)
        try:
            survival_functions = self.model.predict_survival_function(x)
            probabilities = [1.0 - float(fn(self.horizon_days)) for fn in survival_functions]
            return np.clip(np.asarray(probabilities), 0.0, 1.0)
        except Exception:
            risk = self.predict_risk_score(frame)
            return 1.0 / (1.0 + np.exp(-StandardScaler().fit_transform(risk.reshape(-1, 1)).ravel()))

    def _prepare_features(self, frame: pd.DataFrame, fit: bool) -> pd.DataFrame:
        numeric = frame.reindex(columns=self.feature_columns).apply(pd.to_numeric, errors="coerce")
        numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        if self.include_drug_context and "Drug_Exposed" in frame.columns:
            encoded = pd.concat(
                [
                    numeric,
                    pd.get_dummies(frame["Drug_Exposed"].astype(str), prefix="Drug", drop_first=False, dtype=float),
                ],
                axis=1,
            )
        else:
            encoded = numeric

        if fit:
            informative = encoded.columns[encoded.nunique(dropna=False) > 1].tolist()
            self.columns_ = informative if informative else [encoded.columns[0]]
            self.scale_columns_ = [column for column in self.feature_columns if column in self.columns_]
        encoded = encoded.reindex(columns=self.columns_, fill_value=0.0)
        if self.scale_columns_:
            if fit:
                encoded[self.scale_columns_] = self.scaler.fit_transform(encoded[self.scale_columns_])
            else:
                encoded[self.scale_columns_] = self.scaler.transform(encoded[self.scale_columns_])
        return encoded

    @staticmethod
    def _structured_survival_target(frame: pd.DataFrame) -> np.ndarray:
        return np.array(
            list(zip(frame["Event_Observed"].astype(bool), frame["Time_to_Resistance"].astype(float))),
            dtype=[("Event_Observed", "?"), ("Time_to_Resistance", "<f8")],
        )

    @staticmethod
    def _fixed_horizon_event(frame: pd.DataFrame, horizon_days: float) -> np.ndarray:
        return (
            (frame["Event_Observed"].astype(bool))
            & (frame["Time_to_Resistance"].astype(float) <= float(horizon_days))
        ).astype(int).to_numpy()
