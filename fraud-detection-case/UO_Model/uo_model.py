#!/usr/bin/env python
# coding: utf-8
# %%

# %%

from typing import Iterable, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler


class uo_FraudDetector(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        random_state: int = 39,
        n_jobs: Optional[int] = None,
        imbalance_strategy: str = "none",  # NEW param
    ):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.imbalance_strategy = imbalance_strategy

        self._model_ = RandomForestClassifier(
            n_estimators=500,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def fit(self, X, y, sample_weight: Optional[Iterable[float]] = None):
        X_balanced, y_balanced = self._handle_imbalance(X, y)

        if sample_weight is None:
            self._model_.fit(X_balanced, y_balanced)
        else:
            self._model_.fit(X_balanced, y_balanced, sample_weight=sample_weight)

        return self

    def predict(self, X):
        check_is_fitted(self, "_model_")
        return self._model_.predict(X)

    def fit_predict(self, X, y):
        return self.fit(X, y).predict(X)

    def _handle_imbalance(self, X, y):
        if self.imbalance_strategy == "strat_1":
            rus = RandomUnderSampler(sampling_strategy=0.75, random_state=self.random_state)
            X, y = rus.fit_resample(X, y)
    
            ros = RandomOverSampler(sampling_strategy=1.0, random_state=self.random_state)
            X, y = ros.fit_resample(X, y)
    
        elif self.imbalance_strategy == "strat_2":
            rus = RandomUnderSampler(sampling_strategy=0.75, random_state=self.random_state)
            X, y = rus.fit_resample(X, y)
    
            ros = RandomOverSampler(sampling_strategy=0.90, random_state=self.random_state)
            X, y = ros.fit_resample(X, y)
    
        elif self.imbalance_strategy == "strat_3":
            rus = RandomUnderSampler(sampling_strategy=0.75, random_state=self.random_state)
            X, y = rus.fit_resample(X, y)
    
            ros = RandomOverSampler(sampling_strategy=0.80, random_state=self.random_state)
            X, y = ros.fit_resample(X, y)
    
        return X, y

# %%