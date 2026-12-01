#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, ClassifierMixin
from imblearn.over_sampling import SMOTE
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression


class logreg_WhiteBox(BaseEstimator, ClassifierMixin):
    """
    Custom ML model for Lab 2 (Baby Monitor Case).
    Implements Logistic Regression with hyperparameter tuning and imbalance handling.
    """

    def __init__(self, imbalance_strategy=None, random_state=42, plot_title="Feature Engineered Logistic Regression"):
        # internal components
        self.logreg = None
        self.encoder = None
        self.scaler = None
        self.imbalance_strategy = imbalance_strategy
        self.random_state = random_state
        self.plot_title = plot_title

    def _handle_imbalance(self, X, y):
        """
        Handle class imbalance using SMOTE with different strategies.
        """
        if self.imbalance_strategy == "strat_1":
            ros = SMOTE(sampling_strategy=1.0, random_state=self.random_state)
            X, y = ros.fit_resample(X, y)
        elif self.imbalance_strategy == "strat_2":
            ros = SMOTE(sampling_strategy=0.90, random_state=self.random_state)
            X, y = ros.fit_resample(X, y)
        elif self.imbalance_strategy == "strat_3":
            ros = SMOTE(sampling_strategy=0.80, random_state=self.random_state)
            X, y = ros.fit_resample(X, y)
        return X, y

    def fit(self, X, y):
        """
        Train the Logistic Regression model.
        """

        # Identify categorical and numerical columns
        categorical = X.select_dtypes(include=['object']).columns.tolist()
        numerical = [col for col in X.columns if col not in categorical]

        # Encode categorical variables
        self.encoder = OneHotEncoder(drop='first', handle_unknown='ignore')
        encoded_cat = self.encoder.fit_transform(X[categorical]).toarray()
        encoded_cat_df = pd.DataFrame(encoded_cat, columns=self.encoder.get_feature_names_out(categorical))

        # Scale numerical features
        self.scaler = StandardScaler()
        scaled_num = self.scaler.fit_transform(X[numerical])
        scaled_num_df = pd.DataFrame(scaled_num, columns=numerical)

        # Combine processed features
        X_processed = pd.concat([scaled_num_df, encoded_cat_df], axis=1)

        # Handle imbalance if applicable
        X_processed, y = self._handle_imbalance(X_processed, y)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=0.25, random_state=self.random_state, stratify=y
        )

        # Hyperparameter tuning for Logistic Regression
        param_grid = {
            'C': np.logspace(-3, 3, 10),
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear']  # supports both L1 and L2
        }

        grid_search = GridSearchCV(
            estimator=LogisticRegression(max_iter=1000, random_state=self.random_state),
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)
        self.logreg = grid_search.best_estimator_

        print("\nBest Parameters Found:")
        print(grid_search.best_params_)
        print("")

        # Evaluate model
        y_pred = self.logreg.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        tn, fn, fp, tp = cm.ravel()

        accuracy = accuracy_score(y_test, y_pred) * 100
        precision = precision_score(y_test, y_pred, pos_label='At Risk') * 100
        recall = recall_score(y_test, y_pred, pos_label='At Risk') * 100
        f1 = f1_score(y_test, y_pred, pos_label='At Risk') * 100

        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Precision: {precision:.2f}%")
        print(f"Recall: {recall:.2f}%")
        print(f"F1 Score: {f1:.2f}%")

        # Plot confusion matrix
        plt.figure(figsize=(6, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["At Risk", "Healthy"], 
                    yticklabels=["At Risk", "Healthy"])
        plt.title(f"Confusion Matrix - {self.plot_title}")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.show()

        return self

    def predict(self, X):
        """
        Predict class labels for new data.
        """
        check_is_fitted(self, "logreg")

        categorical = X.select_dtypes(include=['object']).columns.tolist()
        numerical = [col for col in X.columns if col not in categorical]

        encoded_cat = self.encoder.transform(X[categorical]).toarray()
        encoded_cat_df = pd.DataFrame(encoded_cat, columns=self.encoder.get_feature_names_out(categorical))

        scaled_num = self.scaler.transform(X[numerical])
        scaled_num_df = pd.DataFrame(scaled_num, columns=numerical)

        X_processed = pd.concat([scaled_num_df, encoded_cat_df], axis=1)
        return self.logreg.predict(X_processed)

    def fit_predict(self, X, y):
        """
        Fit and predict on the same dataset (for internal validation).
        """
        return self.fit(X, y).predict(X)