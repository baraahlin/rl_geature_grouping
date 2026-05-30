from sklearn.datasets import load_breast_cancer

def load_builtin_breast_cancer():
    data = load_breast_cancer()
    return data.data, data.target