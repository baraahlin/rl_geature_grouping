import numpy as np

def normalize(v, arr):
    return (v - arr.min()) / (arr.max() - arr.min() + 1e-8)

def compute_reward(i, action, tasks, relevance, class_contrib, corr, X,
                   lambdas, discard_action, task_capacity):

    rel = normalize(relevance[i], relevance)
    cls = normalize(class_contrib[i], class_contrib)

    if action == discard_action:
        return -(lambdas["lambda6"]
                 + lambdas["lambda7"] * rel
                 + lambdas["lambda8"] * cls)

    task = tasks[action]

    redundancy = 0 if not task else np.mean(corr[i, task])

    similarity = 0
    if task:
        centroid = X[:, task].mean(axis=1)
        if np.std(centroid) > 1e-12:
            similarity = abs(np.corrcoef(X[:, i], centroid)[0, 1])

    complexity = (len(task) + 1) / len(relevance)

    reward = (
        lambdas["lambda1"] * rel
        - lambdas["lambda2"] * redundancy
        + lambdas["lambda3"] * similarity
        - lambdas["lambda4"] * complexity
        + lambdas["lambda5"] * cls
    )

    if task_capacity and len(task) >= task_capacity:
        reward -= lambdas["lambda_capacity"]

    return float(np.clip(reward, -5, 5))