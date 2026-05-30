import numpy as np
from sklearn.feature_selection import mutual_info_classif

class FeatureStats:
    def __init__(self, relevance, class_contrib, corr_matrix):
        self.relevance = relevance
        self.class_contrib = class_contrib
        self.corr_matrix = corr_matrix

def compute_relevance(X, y):
    return mutual_info_classif(X, y, random_state=42)

def compute_class_contribution(X, y):
    labels, counts = np.unique(y, return_counts=True)

    if len(labels) == 2:
        minority = labels[np.argmin(counts)]
        majority = labels[np.argmax(counts)]

        mu_min = X[y == minority].mean(axis=0)
        mu_maj = X[y == majority].mean(axis=0)

        std_min = X[y == minority].std(axis=0)
        std_maj = X[y == majority].std(axis=0)

        return np.abs(mu_min - mu_maj) / (std_min + std_maj + 1e-8)

    contrib = np.zeros(X.shape[1])
    inv = 1 / counts
    weights = inv / inv.sum()

    for l, w in zip(labels, weights):
        mu_l = X[y == l].mean(axis=0)
        mu_rest = X[y != l].mean(axis=0)

        std_l = X[y == l].std(axis=0)
        std_rest = X[y != l].std(axis=0)

        contrib += w * np.abs(mu_l - mu_rest) / (std_l + std_rest + 1e-8)

    return contrib

def compute_corr(X):
    c = np.abs(np.corrcoef(X, rowvar=False))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c)

def build_feature_stats(X, y):
    return FeatureStats(
        compute_relevance(X, y),
        compute_class_contribution(X, y),
        compute_corr(X)
    )