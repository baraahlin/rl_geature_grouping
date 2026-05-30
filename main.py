from src.preprocessing.loader import load_builtin_breast_cancer
from src.preprocessing.feature_stats import build_feature_stats

from src.rl.environment import FeatureGroupingEnv
from src.rl.agent import DQNAgent
from src.rl.trainer import train

from configs.rl_config import RL_CONFIG, LAMBDA_CONFIG
from src.utils.metrics import summarize

import math;
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Load data
#X, y = load_builtin_breast_cancer() #30 Features #works
#X, y = fetch_openml(data_id=1485,  as_frame=False, return_X_y=True) # 500 Features #works
#X, y = fetch_openml(data_id=1464,  as_frame=False, return_X_y=True) #5 feeatures # works
#X, y = fetch_openml(data_id=41026,  as_frame=False, return_X_y=True) #5 feeatures # works
#X, y = fetch_openml("gisette", version=1, as_frame=False, return_X_y=True) # 5000 Features
#X, y = fetch_openml("rcv1", version=1, as_frame=False, return_X_y=True) #
#X, y = fetch_openml("arcene", version=1, as_frame=False, return_X_y=True) # 10000 Features

#X = StandardScaler().fit_transform(X)
#y = y.astype(int)
#'''
X = pd.read_csv("madelon_train.data",sep=" ", header=None)
y = pd.read_csv("madelon_train.labels", header=None)
#'''
#remove empty columns
X = X.dropna(axis=1)
#'''
#convert to numpy
X = X.values
y = y.values.ravel()
#'''
# Stats
stats = build_feature_stats(X, y)

RL_CONFIG["num_tasks"] = int(2 * math.sqrt(X.shape[1]))
RL_CONFIG["task_capacity"] = int(1.5 * (X.shape[1] / RL_CONFIG["num_tasks"]))

# Env
env = FeatureGroupingEnv(
    X,
    stats,
    RL_CONFIG["num_tasks"],
    LAMBDA_CONFIG,
    RL_CONFIG["task_capacity"],
    RL_CONFIG["hard_action_masking"]
)

# State dim = 3 + 2*num_tasks
state_dim = 3 + 2 * RL_CONFIG["num_tasks"]
action_dim = RL_CONFIG["num_tasks"] + 1

agent = DQNAgent(state_dim, action_dim)

# Train
train(env, agent, RL_CONFIG["num_episodes"])

# Final grouping
print("\nFinal grouping:")
print(env.tasks)

print("\nSummary:")
print(summarize(env.tasks))

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("\n=== Task-wise evaluation ===")

for k, features in env.tasks.items():
    if len(features) == 0:
        continue

    clf = RandomForestClassifier()
    clf.fit(X_train[:, features], y_train)

    preds = clf.predict(X_test[:, features])

    print(f"Task {k}:")
    print("  Features:", features)
    print("  Accuracy:", accuracy_score(y_test, preds))
    print("  F1:", f1_score(y_test, preds))


print("\n=== Baseline (All Features) ===")
clf = RandomForestClassifier()
clf.fit(X_train, y_train)
preds = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, preds))
print("F1:", f1_score(y_test, preds))