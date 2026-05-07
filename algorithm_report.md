# Complete Algorithm & Architecture Report
## Hydraulic System Condition Monitoring via WACSK-SVM

This document provides a step-by-step description of the entire pipeline — from raw sensor data through feature transformation to classification — covering the novel Wavelet-Anchored Spectral Kernel SVM (WACSK-SVM) and all baseline models.

---

## 1. Dataset Description

**Source:** arnabbiswas1/hydraulic-system-condition-monitoring (Kaggle)

The dataset records 2205 operating cycles from a hydraulic test rig. Each cycle is a 60-second measurement window from 17 physical sensors sampled at different rates.

### 1.1 Sensor Inventory

| Sensor Group       | Sensors                       | Sampling Rate | Time Steps per Cycle (T) | Physical Quantity |
|--------------------|-------------------------------|---------------|--------------------------|-------------------|
| Pressure           | PS1, PS2, PS3, PS4, PS5, PS6  | 100 Hz        | 6000                     | Bar               |
| Motor Power        | EPS1                          | 100 Hz        | 6000                     | Watts             |
| Vibration          | VS1                           | 100 Hz        | 6000                     | mm/s              |
| Volume Flow        | FS1, FS2                      | 10 Hz         | 600                      | l/min             |
| Temperature        | TS1, TS2, TS3, TS4            | 1 Hz          | 60                       | deg C             |
| Cooling Efficiency | CE                            | 1 Hz          | 60                       | %                 |
| Cooling Power      | CP                            | 1 Hz          | 60                       | kW                |
| Efficiency Factor  | SE                            | 1 Hz          | 60                       | %                 |

**Total sensors:** S = 17

Each sensor file is a matrix of shape (2205 x T), where each row is one cycle.

### 1.2 Target Variables (Labels)

Each cycle has 4 independent condition labels read from profile.txt:

| Target             | Classes          | Meaning                                  |
|--------------------|------------------|------------------------------------------|
| cooler_condition   | 3, 20, 100       | Close to total failure -> Full efficiency |
| valve_condition    | 100, 90, 80, 73  | Optimal -> Severe lag                     |
| pump_leakage       | 0, 1, 2          | No leakage -> Severe leakage             |
| accumulator        | 130, 115, 100, 90| Optimal -> Close to total failure         |

### 1.3 Data Split

Using sklearn.model_selection.train_test_split with random_state=42:

    X_train shape: (1543, 385)
    X_test shape:  (662, 385)

- Train: 1543 cycles (70%)
- Test: 662 cycles (30%)

---

## 2. Feature Transformation Pipeline

Raw time-series signals cannot be directly fed into SVMs because (a) sensors have different lengths and (b) the dimensionality would be enormous. We project every cycle into a fixed 385-dimensional wavelet-statistical feature space.

### 2.1 Step 1: Discrete Wavelet Transform (DWT)

**Wavelet family:** Daubechies-4 (db4)
**Requested decomposition level:** L = 4
**Actual level:** L_actual = min(L, L_max), where L_max = floor(log2(T / (N_psi - 1))) and N_psi = 8 is the db4 filter length.

For a sensor signal s of length T belonging to one cycle, the DWT recursively applies a pair of conjugate mirror filters:

**Low-pass (scaling) filter** h[n] and **high-pass (wavelet) filter** g[n]:

    g[n] = (-1)^n * h[N_psi - 1 - n]

At each decomposition level j = 1, 2, ..., L_actual:

    Approximation:  cA_j[k] = SUM_n { h[n - 2k] * cA_{j-1}[n] }
    Detail:         cD_j[k] = SUM_n { g[n - 2k] * cA_{j-1}[n] }

where cA_0 = s (the original signal), and downsampling by 2 is implicit.

**Output per sensor:** A list of coefficient vectors:

    W = [cA_L, cD_L, cD_{L-1}, ..., cD_1]

**Coefficient lengths** (approximate, due to filter convolution):

    length(cA_j) ~ ceil(T / 2^j) + (N_psi - 1)

**Concrete example for PS1** (T = 6000, L_actual = 4):

| Coefficient | Level | Approx. Length | Frequency Band           |
|-------------|-------|----------------|--------------------------|
| cA_4        | 4     | ~381           | 0 - 3.125 Hz (trend)     |
| cD_4        | 4     | ~381           | 3.125 - 6.25 Hz          |
| cD_3        | 3     | ~757           | 6.25 - 12.5 Hz           |
| cD_2        | 2     | ~1507          | 12.5 - 25 Hz             |
| cD_1        | 1     | ~3004          | 25 - 50 Hz (high-freq)   |

This yields 5 coefficient vectors per high-frequency sensor (PS1-PS6, EPS1, FS1, FS2).

For low-frequency sensors (TS1-TS4, CE, CP, SE) with T = 60: L_max = 3, so only 4 coefficient vectors are produced.

**Total wavelet scales across all 17 sensors:**

    (10 sensors x 5 scales) + (7 sensors x 4 scales) = 50 + 28 = 78
    Actual = 77 (VS1 gets L_max=3 due to signal length, producing 4 scales instead of 5)

### 2.2 Step 2: Statistical Anchoring

For each coefficient vector c = [c_1, c_2, ..., c_M] of length M, we compute 5 statistical descriptors:

#### 2.2.1 Energy
Measures the total power content at that frequency scale:

    Energy(c) = (1/M) * SUM_{i=1}^{M} (c_i)^2

(Implementation uses M + 1e-8 to prevent division by zero.)

#### 2.2.2 Shannon Entropy
Measures the information content / disorder of the coefficient distribution:

    Entropy(c) = - SUM_{i=1}^{M} p_i * ln(p_i)

where the probability distribution is computed from absolute values:

    p_i = |c_i| / SUM_{k=1}^{M} |c_k|,   only for p_i > 0

(Uses scipy.stats.entropy internally.)

#### 2.2.3 Mean
The arithmetic average of the coefficients:

    Mean(c) = (1/M) * SUM_{i=1}^{M} c_i

#### 2.2.4 Standard Deviation
Measures the spread of wavelet coefficients around the mean:

    Std(c) = sqrt( (1/M) * SUM_{i=1}^{M} (c_i - mean)^2 )

#### 2.2.5 Excess Kurtosis
Measures the "tailedness" of the distribution — high kurtosis indicates sharp transient spikes (fault signatures):

    Kurtosis(c) = [ (1/M) * SUM_{i=1}^{M} (c_i - mean)^4 ] / std^4  -  3

(Uses scipy.stats.kurtosis with Fisher's definition. NaN values are replaced with 0.)

### 2.3 Final Feature Vector

For each cycle, we concatenate the 5 statistics across all 77 wavelet scales from all 17 sensors:

    x = [E_1, H_1, mu_1, sigma_1, kappa_1,   <-- Scale 1 (PS1_Approx)
         E_2, H_2, mu_2, sigma_2, kappa_2,   <-- Scale 2 (PS1_Detail_4)
         ...
         E_77, H_77, mu_77, sigma_77, kappa_77]  <-- Scale 77 (SE_Detail_1)

    x is a vector of dimension 385  (77 scales x 5 statistics = 385)

**Complete feature matrix:** X has shape (2205, 385)

### 2.4 Standardization

Before model training, features are z-score normalized:

    x_hat_ij = (x_ij - mean_j) / std_j

where mean_j and std_j are the mean and standard deviation of feature j computed on the training set.

---

## 3. Baseline Models

All baselines are trained on the standardized feature matrix X_train_scaled of shape (1543, 385).

### 3.1 Logistic Regression (logreg)

**Algorithm:** Multinomial logistic regression with L2 regularization.

For K classes, the model learns weight matrices W of shape (385 x K) and bias b of shape (K,):

    P(y = k | x) = exp(w_k^T * x + b_k) / SUM_{j=1}^{K} exp(w_j^T * x + b_j)

**Loss function** (regularized cross-entropy):

    Loss(W, b) = - SUM_{i=1}^{N} SUM_{k=1}^{K} I[y_i = k] * ln(P(y_i = k | x_i))
                 + (1 / 2C) * ||W||^2

**Configuration:**
- Solver: L-BFGS (quasi-Newton optimization)
- max_iter = 2000
- class_weight = 'balanced' (inversely proportional to class frequency)

### 3.2 Linear SVM (svm_linear)

**Algorithm:** Support Vector Classification with a linear kernel.

**Kernel function:**

    K_Linear(x_i, x_j) = x_i^T * x_j    (dot product)

**Primal optimization** (soft-margin):

    minimize    (1/2) * ||w||^2 + C * SUM_{i=1}^{N} xi_i

    subject to: y_i * (w^T * x_i + b) >= 1 - xi_i
                xi_i >= 0   for all i

where xi_i are slack variables allowing misclassification.

**Dual formulation** (what sklearn actually solves):

    maximize    SUM_{i=1}^{N} lambda_i
                - (1/2) * SUM_{i,j} lambda_i * lambda_j * y_i * y_j * K_Linear(x_i, x_j)

    subject to: 0 <= lambda_i <= C
                SUM_{i} lambda_i * y_i = 0

**Decision function:**

    f(x) = SUM_{i in SV} lambda_i * y_i * K_Linear(x_i, x) + b

**Configuration:**
- class_weight = 'balanced'
- probability = True (enables Platt scaling for probabilistic outputs)

### 3.3 Polynomial SVM (svm_poly)

**Algorithm:** SVM with a degree-3 polynomial kernel to capture non-linear feature interactions.

**Kernel function:**

    K_Poly(x_i, x_j) = (gamma * x_i^T * x_j + r)^d

**Configuration:**
- Degree d = 3
- gamma = 1 / (385 * Var(X))    (sklearn 'scale' default)
- Coef r = 0 (default)
- class_weight = 'balanced'

---

## 4. Novel Architecture: WACSK-SVM

### 4.1 Motivation & Problem Statement

Standard kernels have fundamental limitations on wavelet-derived features:

| Kernel       | Formula                              | Limitation on Wavelet Features                                          |
|-------------|--------------------------------------|-------------------------------------------------------------------------|
| RBF         | exp(-gamma * ||x-y||_2^2)            | L2 norm is dominated by high-kurtosis outliers in detail coefficients   |
| Linear      | x^T * y                             | Cannot capture non-linear frequency-domain interactions between sensors |
| Polynomial  | (gamma * x^T * y + r)^d             | Captures interactions but is not robust to scale differences            |

WACSK-SVM fuses two complementary kernel families into a single composite kernel matrix.

### 4.2 Architecture: The Composite Kernel

Let x, y be two standardized feature vectors of dimension 385.

#### Component 1: Laplacian Kernel (Local Robustness via L1 Norm)

    K_Lap(x, y) = exp( -gamma * SUM_{j=1}^{385} |x_j - y_j| )
                = exp( -gamma * ||x - y||_1 )

**Why L1?** The Manhattan distance (L1) is far more robust to outlier wavelet coefficients than L2. If a single kurtosis feature spikes to an extreme value, L1 treats it as a linear penalty while L2 squares it — catastrophically distorting the similarity measure.

#### Component 2: Polynomial Kernel (Global Cross-Sensor Interactions)

    K_Poly(x, y) = (gamma * x^T * y + 1)^d

**Why Polynomial?** The degree-d polynomial implicitly maps features into a space containing all monomials up to degree d. This captures multiplicative interactions like "PS1_energy * TS2_entropy", which are physically meaningful (pressure-temperature coupling in hydraulic faults).

#### The WACSK Composite Kernel

    +---------------------------------------------------------------+
    |                                                               |
    |   K_WACSK(x, y) = alpha * K_Lap(x, y) + (1-alpha) * K_Poly(x, y) |
    |                                                               |
    +---------------------------------------------------------------+

where alpha is in [0, 1] and controls the balance between local robustness and global interaction modeling.

**Mercer's Theorem Compliance:** Both K_Lap and K_Poly are valid positive semi-definite (PSD) kernels. A convex combination of PSD kernels is also PSD. Therefore K_WACSK is a valid Mercer kernel and the SVM dual optimization is guaranteed to converge to a global optimum.

### 4.3 Dynamic Gamma Computation

The bandwidth parameter gamma is computed dynamically from the training data:

    If mode = 'scale':   gamma = 1 / (d * Var(X))
    If mode = 'auto':    gamma = 1 / d
    Otherwise:           gamma = user-specified fixed value

where d = 385 is the feature dimensionality and Var(X) is the total variance of the input matrix.

### 4.4 Kernel Matrix Computation

**Training phase:** The precomputed kernel matrix is:

    K_train has shape (1543, 1543)
    K_train[i][j] = K_WACSK(x_i, x_j)    for all training pairs

**Test phase:** The cross-kernel matrix is:

    K_test has shape (662, 1543)
    K_test[i][j] = K_WACSK(x_i_test, x_j_train)

### 4.5 SVM Dual Optimization with Precomputed Kernel

The SVM solves the following Lagrangian dual using the precomputed K_train:

    maximize    SUM_{i=1}^{N_train} lambda_i
                - (1/2) * SUM_{i=1}^{N_train} SUM_{j=1}^{N_train} lambda_i * lambda_j * y_i * y_j * K_train[i][j]

    subject to: 0 <= lambda_i <= C
                SUM_{i=1}^{N_train} lambda_i * y_i = 0

**Decision function at test time:**

    f(x_test) = SUM_{i in SV} lambda_i * y_i * K_test[test_idx, i] + b

where SV denotes the set of support vectors with lambda_i > 0.

### 4.6 Hyperparameter Search Space

The following grid is searched via 3-fold Stratified Cross-Validation using GridSearchCV:

| Parameter          | Symbol  | Search Values          | Count |
|--------------------|---------|------------------------|-------|
| Regularization     | C       | {0.1, 1, 10, 100}     | 4     |
| Bandwidth          | gamma   | {'scale', 0.1, 0.01}  | 3     |
| Kernel Mixture     | alpha   | {0.2, 0.5, 0.8}       | 3     |
| Polynomial Degree  | d       | {2, 3}                 | 2     |

**Total configurations per target:** 4 x 3 x 3 x 2 = 72
**Total fits per target:** 72 configs x 3 folds = 216 model fits

### 4.7 Class Balancing

All models use class_weight = 'balanced', which automatically adjusts the per-class penalty:

    C_k = C * N_train / (K * n_k)

where n_k is the number of samples in class k and K is the number of classes.

---

## 5. Evaluation Metrics

All metrics are computed on the held-out test set (N_test = 662).

### 5.1 Accuracy

    Accuracy = (Number of correct predictions) / N_test

### 5.2 Weighted Precision, Recall, F1

For multi-class problems, metrics are computed per-class and then weighted-averaged by class support:

    Precision_k = TP_k / (TP_k + FP_k)
    Recall_k    = TP_k / (TP_k + FN_k)
    F1_k        = 2 * Precision_k * Recall_k / (Precision_k + Recall_k)

    Weighted-F1 = SUM_{k=1}^{K} (n_k / N_test) * F1_k

### 5.3 ROC-AUC (One-vs-Rest)

For multi-class targets, we compute the macro-averaged ROC-AUC using probability outputs from Platt scaling:

    AUC_OvR = (1/K) * SUM_{k=1}^{K} AUC(y_k, P(y=k | x))

---

## 6. Final Results

### 6.1 Cross-Validation Results (Training Set, 3-Fold CV)

| Target           | LogReg | SVM Linear | SVM Poly | WACSK-SVM  | Winner                 |
|------------------|--------|------------|----------|------------|------------------------|
| cooler_condition | 0.9987 | 0.9981     | 0.9819   | 0.9987     | Tied (LogReg/WACSK)    |
| valve_condition  | 0.9994 | 0.9994     | 0.9864   | 0.9987     | LogReg                 |
| pump_leakage     | 0.9196 | 0.9598     | 0.7051   | 0.9598     | Tied (Linear/WACSK)    |
| accumulator      | 0.8613 | 0.8976     | 0.6487   | 0.9443     | ** WACSK-SVM (BEST) ** |

### 6.2 Test Set Results (Best Model per Target)

| Target           | Best Model | Accuracy | Precision | Recall | F1     | ROC-AUC |
|------------------|------------|----------|-----------|--------|--------|---------|
| cooler_condition | logreg     | 0.9955   | 0.9955    | 0.9955 | 0.9955 | 0.9999  |
| valve_condition  | svm_linear | 0.9970   | 0.9970    | 0.9970 | 0.9970 | 0.9999  |
| pump_leakage     | svm_linear | 0.9940   | 0.9941    | 0.9940 | 0.9940 | 0.9994  |
| accumulator      | wacsk_svm  | 0.9592   | 0.9596    | 0.9592 | 0.9593 | 0.9976  |

### 6.3 Training Time Comparison

| Target           | LogReg | SVM Linear | SVM Poly | WACSK-SVM |
|------------------|--------|------------|----------|-----------|
| cooler_condition | 3.02s  | 2.71s      | 3.50s    | 12.60s    |
| valve_condition  | 0.19s  | 0.51s      | 1.59s    | 11.64s    |
| pump_leakage     | 0.30s  | 1.08s      | 1.50s    | 11.64s    |
| accumulator      | 0.31s  | 0.97s      | 1.68s    | 11.97s    |

The WACSK-SVM takes ~12 seconds per target because it evaluates 216 model fits (72 hyperparameter combinations x 3 CV folds). This is still extremely fast — the entire 4-target pipeline completes in under 48 seconds.

---

## 7. End-to-End Pipeline Summary

    Step 1: Load Raw Data
        Input:  17 sensor .txt files + profile.txt
        Output: data_dict = {sensor_name -> array(2205, T)}, targets DataFrame(2205, 4)

    Step 2: Discrete Wavelet Transform (db4, level=4)
        Input:  One sensor signal of length T
        Output: List of coefficient vectors [cA_L, cD_L, ..., cD_1]
        Applied to: All 17 sensors x 2205 cycles = 77 scales per cycle

    Step 3: Statistical Anchoring (5 statistics per scale)
        Input:  77 coefficient vectors per cycle
        Output: Feature vector of length 385 (77 x 5)

    Step 4: Build Feature Matrix
        Output: X with shape (2205, 385)

    Step 5: Train/Test Split (70/30)
        Output: X_train (1543, 385), X_test (662, 385)

    Step 6: Standardization (z-score)
        Output: X_train_scaled (1543, 385), X_test_scaled (662, 385)

    Step 7: Model Training (per target, 4 targets total)
        - LogReg: Direct fit
        - SVM Linear: Direct fit
        - SVM Poly (d=3): Direct fit
        - WACSK-SVM: GridSearchCV over 72 configs x 3 folds = 216 fits

    Step 8: Select Best Model per Target (by CV accuracy)

    Step 9: Evaluate on Test Set
        Output: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix

    Step 10: Generate Report & Plots
