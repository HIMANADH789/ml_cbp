import numpy as np
from sklearn.svm import SVC
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel, polynomial_kernel
from sklearn.base import BaseEstimator, ClassifierMixin

class WACSKSVM(BaseEstimator, ClassifierMixin):
    """
    Wavelet-Anchored Spectral Kernel SVM.
    Computes a composite Laplacian-Polynomial kernel over multi-scale wavelet statistics.
    """
    def __init__(self, C=1.0, gamma='scale', alpha=0.5, degree=3):
        self.C = C
        self.gamma = gamma
        self.alpha = alpha
        self.degree = degree
        self.svm = SVC(C=self.C, kernel='precomputed', class_weight='balanced', probability=True)
        self.X_train_ = None
        
    def _custom_kernel(self, X, Y=None):
        if Y is None:
            Y = X
        
        # Use dynamic gamma based on feature variance
        if self.gamma == 'scale':
            var = X.var()
            gamma = 1.0 / (X.shape[1] * var) if var != 0 else 1.0
        elif self.gamma == 'auto':
            gamma = 1.0 / X.shape[1]
        else:
            try:
                gamma = float(self.gamma)
            except:
                gamma = 1.0
                
        # The Spectral Kernel over Wavelet anchors
        # Laplacian captures local non-linear features robustly (L1 norm)
        K_lap = laplacian_kernel(X, Y, gamma=gamma)
        # Polynomial captures global feature interactions
        K_poly = polynomial_kernel(X, Y, degree=self.degree, gamma=gamma, coef0=1.0)
        
        K = self.alpha * K_lap + (1.0 - self.alpha) * K_poly
        return K

    def fit(self, X, y):
        # IMPORTANT: GridSearchCV sets self.C but not self.svm.C
        # We must re-instantiate the SVC model before training
        self.svm = SVC(C=self.C, kernel='precomputed', class_weight='balanced', probability=True)
        
        self.X_train_ = X
        K_train = self._custom_kernel(X)
        self.svm.fit(K_train, y)
        self.classes_ = self.svm.classes_
        return self

    def predict(self, X):
        K_test = self._custom_kernel(X, self.X_train_)
        return self.svm.predict(K_test)
        
    def predict_proba(self, X):
        if hasattr(self.svm, "predict_proba"):
            K_test = self._custom_kernel(X, self.X_train_)
            return self.svm.predict_proba(K_test)
        raise NotImplementedError("Probabilities not enabled")
