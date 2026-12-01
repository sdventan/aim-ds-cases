#!/usr/bin/env python
# coding: utf-8

# In[1]:


from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np

class WhiteBox(BaseEstimator, ClassifierMixin):
    """
    Custom ML model for Lab 2 (Baby Monitor Case).
    This class follows scikit-learn's estimator structure.
    """

    def __init__(self):
        # initialize any parameters here
        pass

    def fit(self, X, y):
        """
        Train the model.
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Training labels
        """
        # training logic goes here
        return self

    def predict(self, X):
        """
        Predict class labels.
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        Returns
        -------
        y_pred : array-like, shape (n_samples,)
        """
        # dummy prediction (all zeros for now)
        return np.zeros(len(X), dtype=int)

    def fit_predict(self, X, y):
        """
        Fit the model and return predictions on the training set.
        """
        self.fit(X, y)
        return self.predict(X)


# In[ ]:




