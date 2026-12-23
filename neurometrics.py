import random

import numpy as np
from scipy.signal import welch
from scipy.special import softmax
from sklearn.feature_selection import mutual_info_classif


BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
MEASURES = [
    "relative delta power", "relative theta power", "relative alpha power",
    "relative beta power", "relative gamma power", "spectral entropy",
    "aperiodic slope", "line length", "Hjorth mobility", "Hjorth complexity",
    "zero-crossing rate", "kurtosis",
]
NAMES = [f"{stat} {name}" for stat in ("Mean", "Std of", "Median", "IQR of")
         for name in MEASURES]

LEVELS = ["low", "relatively low", "moderate", "relatively high", "high"]
TEMPLATES = [
    "The signal shows that {}, {}, {}, and {}.",
    "In this segment, {}, {}, {}, and {}.",
    "The signal indicates that {}, {}, {}, and {}.",
    "The following patterns are present. {}, {}, {}, and {}.",
]


def extract_features(signal):
    x = np.asarray(signal, dtype=np.float64)
    eps = 1e-8
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + eps)
    size = min(256, x.shape[1])
    f, power = welch(x, fs=200, window="hann", nperseg=size,
                     noverlap=size // 2, detrend="constant", axis=1)
    band = (f >= 0.5) & (f <= 45)
    total = power[:, band].sum(axis=1) + eps
    measures = []
    for low, high in BANDS:
        selected = (f >= low) & (f < high)
        measures.append(power[:, selected].sum(axis=1) / total)
    p = power[:, band] / total[:, None]
    entropy = -(p * np.log(p + eps)).sum(axis=1) / np.log(p.shape[1])
    fit = (f >= 2) & (f <= 40)
    slope = np.polyfit(np.log10(f[fit]), np.log10(power[:, fit].T + eps), 1)[0]
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    length = np.abs(dx).mean(axis=1)
    mobility = np.sqrt(dx.var(axis=1) / (x.var(axis=1) + eps))
    complexity = np.sqrt(ddx.var(axis=1) / (dx.var(axis=1) + eps)) / (mobility + eps)
    crossings = (x[:, 1:] * x[:, :-1] < 0).mean(axis=1)
    kurtosis = (x ** 4).mean(axis=1) / (x.var(axis=1) ** 2 + eps)
    measures.extend([entropy, slope, length, mobility, complexity, crossings, kurtosis])
    values = np.stack(measures)
    q1, q3 = np.percentile(values, [25, 75], axis=1)
    return np.concatenate([values.mean(axis=1), values.std(axis=1),
                           np.median(values, axis=1), q3 - q1])


def build_traces(signals, labels, alpha):
    features = np.stack([extract_features(x.numpy()) for x in signals])
    x = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    scores = mutual_info_classif(x, labels, n_neighbors=10, random_state=42)
    probabilities = softmax(alpha * scores)
    thresholds = np.quantile(x, [0.2, 0.4, 0.6, 0.8], axis=0)
    traces = []
    for row in x:
        picks = np.random.choice(len(NAMES), size=4, replace=False, p=probabilities)
        phrases = []
        for j in picks:
            level = np.searchsorted(thresholds[:, j], row[j], side="right")
            phrases.append(f"{NAMES[j]} is {LEVELS[level]}")
        traces.append(random.choice(TEMPLATES).format(*phrases))
    return traces
