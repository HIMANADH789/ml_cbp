from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

def get_baselines():
    return {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "svm_linear": SVC(kernel="linear", class_weight="balanced", probability=True),
        "svm_poly": SVC(kernel="poly", degree=3, class_weight="balanced", probability=True)
    }
