import numpy as np
def confusion(y, pred):
    tp = np.sum((y == 1) & (pred == 1))
    tn = np.sum((y == 0) & (pred == 0))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))
    return tn, fp, fn, tp
def scores(y, pred):
    tn, fp, fn, tp = confusion(y, pred)
    accuracy = (tp + tn) / len(y)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return accuracy, precision, recall, f1
def roc_auc(y, proba):
    thresholds = np.concatenate(([np.inf], np.sort(np.unique(proba))[::-1]))
    tpr = np.array([np.mean(proba[y == 1] >= t) for t in thresholds])
    fpr = np.array([np.mean(proba[y == 0] >= t) for t in thresholds])
    return fpr, tpr, np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)