import numpy as np

def build_state(i, tasks, usage, relevance, class_contrib, corr, X):

    rel = (relevance[i] - relevance.min()) / (relevance.max() - relevance.min() + 1e-8)
    cls = (class_contrib[i] - class_contrib.min()) / (class_contrib.max() - class_contrib.min() + 1e-8)
    hist = usage[i] / (usage.max() + 1e-8)

    redundancies = []
    similarities = []

    for k in range(len(tasks)):
        task = tasks[k]

        if len(task) == 0:
            redundancies.append(0)
            similarities.append(0)
            continue

        redundancies.append(np.mean(corr[i, task]))

        centroid = X[:, task].mean(axis=1)
        if np.std(centroid) < 1e-12:
            similarities.append(0)
        else:
            similarities.append(abs(np.corrcoef(X[:, i], centroid)[0, 1]))

    return np.array([rel, cls, hist] + redundancies + similarities, dtype=np.float32)