# Complete Algorithm & Architecture Report
## Hydraulic System Condition Monitoring via WACSK-SVM

This document provides a mathematically rigorous, step-by-step description of the entire pipeline — from raw sensor data through feature transformation to classification — covering the novel **Wavelet-Anchored Spectral Kernel SVM (WACSK-SVM)** and all baseline models.

---

## 1. Dataset Description

**Source:** `arnabbiswas1/hydraulic-system-condition-monitoring` (Kaggle)

The dataset records **2205 operating cycles** from a hydraulic test rig. Each cycle is a 60-second measurement window from 17 physical sensors sampled at different rates.

### 1.1 Sensor Inventory

| Sensor Group | Sensors | Sampling Rate | Time Steps per Cycle ($T$) | Physical Quantity |
|---|---|---|---|---|
| Pressure | PS1, PS2, PS3, PS4, PS5, PS6 | 100 Hz | 6000 | Bar |
| Motor Power | EPS1 | 100 Hz | 6000 | Watts |
| Vibration | VS1 | 100 Hz | 6000 | mm/s |
| Volume Flow | FS1, FS2 | 10 Hz | 600 | l/min |
| Temperature | TS1, TS2, TS3, TS4 | 1 Hz | 60 | °C |
| Cooling Efficiency | CE | 1 Hz | 60 | % |
| Cooling Power | CP | 1 Hz | 60 | kW |
| Efficiency Factor | SE | 1 Hz | 60 | % |

**Total sensors:** $S = 17$

Each sensor file is a matrix of shape $(2205 \times T)$, where each row is one cycle.

### 1.2 Target Variables (Labels)

Each cycle has 4 independent condition labels read from `profile.txt`:

| Target | Classes | Meaning |
|---|---|---|
| `cooler_condition` | 3, 20, 100 | Close to total failure → Full efficiency |
| `valve_condition` | 100, 90, 80, 73 | Optimal → Severe lag |
| `pump_leakage` | 0, 1, 2 | No leakage → Severe leakage |
| `accumulator` | 130, 115, 100, 90 | Optimal → Close to total failure |

### 1.3 Data Split

Using `sklearn.model_selection.train_test_split` with `random_state=42`:

$$\mathbf{X}_{train} \in \mathbb{R}^{1543 \times 385}, \quad \mathbf{X}_{test} \in \mathbb{R}^{662 \times 385}$$

- **Train:** 1543 cycles (70%)
- **Test:** 662 cycles (30%)

---

## 2. Feature Transformation Pipeline

Raw time-series signals cannot be directly fed into SVMs because (a) sensors have different lengths and (b) the dimensionality would be enormous. We project every cycle into a fixed 385-dimensional wavelet-statistical feature space.

### 2.1 Step 1: Discrete Wavelet Transform (DWT)

**Wavelet family:** Daubechies-4 (`db4`)  
**Requested decomposition level:** $L = 4$  
**Actual level:** $L_{actual} = \min(L,\ L_{max})$, where $L_{max} = \lfloor \log_2(T / (N_{\psi} - 1)) \rfloor$ and $N_{\psi} = 8$ is the `db4` filter length.

For a sensor signal $\mathbf{s} \in \mathbb{R}^{T}$ belonging to one cycle, the DWT recursively applies a pair of conjugate mirror filters:

**Low-pass (scaling) filter** $h[n]$ and **high-pass (wavelet) filter** $g[n]$:

$$g[n] = (-1)^n \cdot h[N_\psi - 1 - n]$$

At each decomposition level $j = 1, 2, \dots, L_{actual}$:

$$cA_j[k] = \sum_{n} h[n - 2k] \cdot cA_{j-1}[n] \quad \text{(Approximation coefficients)}$$

$$cD_j[k] = \sum_{n} g[n - 2k] \cdot cA_{j-1}[n] \quad \text{(Detail coefficients)}$$

where $cA_0 = \mathbf{s}$ (the original signal), and downsampling by 2 is implicit.

**Output per sensor:** A list of coefficient vectors:

$$\mathcal{W} = [cA_{L_{actual}},\ cD_{L_{actual}},\ cD_{L_{actual}-1},\ \dots,\ cD_1]$$

**Coefficient lengths** (approximate, due to filter convolution):

$$|cA_j| \approx \lceil T / 2^j \rceil + (N_\psi - 1)$$

**Concrete example for PS1** ($T = 6000$, $L_{actual} = 4$):

| Coefficient | Level | Approx. Length | Frequency Band |
|---|---|---|---|
| $cA_4$ | 4 | ~381 | 0–3.125 Hz (trend) |
| $cD_4$ | 4 | ~381 | 3.125–6.25 Hz |
| $cD_3$ | 3 | ~757 | 6.25–12.5 Hz |
| $cD_2$ | 2 | ~1507 | 12.5–25 Hz |
| $cD_1$ | 1 | ~3004 | 25–50 Hz (high-freq noise) |

This yields **5 coefficient vectors** per high-frequency sensor (PS1–PS6, EPS1, VS1, FS1, FS2).

**For low-frequency sensors** (TS1–TS4, CE, CP, SE) with $T = 60$: $L_{max} = 3$, so only **4 coefficient vectors** are produced.

**Total wavelet scales across all 17 sensors:**

$$\underbrace{10 \text{ sensors} \times 5}_{\text{100 Hz \& 10 Hz}} + \underbrace{7 \text{ sensors} \times 4}_{\text{1 Hz}} = 50 + 28 = 78 \text{ (but actual = 77 due to VS1 getting } L_{max}=3\text{)}$$

> [!NOTE]
> VS1, despite being 100 Hz, may produce $L_{max} = 3$ depending on the exact signal length after loading, reducing its scales to 4. The actual count from the trained model metadata is **77 scales**.

### 2.2 Step 2: Statistical Anchoring

For each coefficient vector $\mathbf{c} = [c_1, c_2, \dots, c_M]$ of length $M$, we compute 5 statistical descriptors:

#### 2.2.1 Energy
Measures the total power content at that frequency scale:

$$E(\mathbf{c}) = \frac{1}{M} \sum_{i=1}^{M} c_i^2$$

*(Implementation uses $M + 10^{-8}$ to prevent division by zero.)*

#### 2.2.2 Shannon Entropy
Measures the information content / disorder of the coefficient distribution:

$$H(\mathbf{c}) = -\sum_{i=1}^{M} p_i \ln(p_i)$$

where the probability distribution is computed from absolute values:

$$p_i = \frac{|c_i|}{\sum_{k=1}^M |c_k|}, \quad \text{with } p_i > 0 \text{ only}$$

*(Uses `scipy.stats.entropy` internally.)*

#### 2.2.3 Mean
The arithmetic average of the coefficients:

$$\mu(\mathbf{c}) = \frac{1}{M} \sum_{i=1}^{M} c_i$$

#### 2.2.4 Standard Deviation
Measures the spread of wavelet coefficients around the mean:

$$\sigma(\mathbf{c}) = \sqrt{\frac{1}{M} \sum_{i=1}^{M} (c_i - \mu)^2}$$

#### 2.2.5 Excess Kurtosis
Measures the "tailedness" of the distribution — high kurtosis indicates sharp transient spikes (fault signatures):

$$\kappa(\mathbf{c}) = \frac{\frac{1}{M} \sum_{i=1}^{M} (c_i - \mu)^4}{\sigma^4} - 3$$

*(Uses `scipy.stats.kurtosis` with Fisher's definition. NaN values are replaced with 0.)*

### 2.3 Final Feature Vector

For each cycle, we concatenate the 5 statistics across all 77 wavelet scales from all 17 sensors:

$$\mathbf{x} = [\underbrace{E_1, H_1, \mu_1, \sigma_1, \kappa_1}_{\text{Scale 1 (PS1\_Approx)}},\ \underbrace{E_2, H_2, \mu_2, \sigma_2, \kappa_2}_{\text{Scale 2 (PS1\_Detail\_4)}},\ \dots,\ \underbrace{E_{77}, H_{77}, \mu_{77}, \sigma_{77}, \kappa_{77}}_{\text{Scale 77 (SE\_Detail\_1)}}]$$

$$\mathbf{x} \in \mathbb{R}^{385} \quad (77 \times 5 = 385)$$

**Complete feature matrix:** $\mathbf{X} \in \mathbb{R}^{2205 \times 385}$

### 2.4 Standardization

Before model training, features are z-score normalized:

$$\hat{x}_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

where $\mu_j$ and $\sigma_j$ are the mean and standard deviation of feature $j$ computed on the training set.

---

## 3. Baseline Models

All baselines are trained on the standardized feature matrix $\hat{\mathbf{X}}_{train} \in \mathbb{R}^{1543 \times 385}$.

### 3.1 Logistic Regression (`logreg`)

**Algorithm:** Multinomial logistic regression with L2 regularization.

For $K$ classes, the model learns weight matrices $\mathbf{W} \in \mathbb{R}^{385 \times K}$ and bias $\mathbf{b} \in \mathbb{R}^K$:

$$P(y = k \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_k^T \mathbf{x} + b_k)}{\sum_{j=1}^K \exp(\mathbf{w}_j^T \mathbf{x} + b_j)}$$

**Loss function** (regularized cross-entropy):

$$\mathcal{L}(\mathbf{W}, \mathbf{b}) = -\sum_{i=1}^{N} \sum_{k=1}^{K} \mathbb{1}[y_i = k] \ln P(y_i = k \mid \mathbf{x}_i) + \frac{1}{2C} \|\mathbf{W}\|_F^2$$

**Configuration:**
- Solver: L-BFGS (quasi-Newton optimization)
- `max_iter = 2000`
- `class_weight = 'balanced'` (inversely proportional to class frequency)

### 3.2 Linear SVM (`svm_linear`)

**Algorithm:** Support Vector Classification with a linear kernel.

**Kernel function:**

$$K_{Lin}(\mathbf{x}_i, \mathbf{x}_j) = \mathbf{x}_i^T \mathbf{x}_j$$

**Primal optimization** (soft-margin):

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \quad \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^{N} \xi_i$$

$$\text{subject to:} \quad y_i (\mathbf{w}^T \mathbf{x}_i + b) \geq 1 - \xi_i, \quad \xi_i \geq 0 \quad \forall i$$

**Dual formulation** (what sklearn actually solves):

$$\max_{\boldsymbol{\lambda}} \sum_{i=1}^{N} \lambda_i - \frac{1}{2} \sum_{i,j} \lambda_i \lambda_j y_i y_j K_{Lin}(\mathbf{x}_i, \mathbf{x}_j)$$

$$\text{subject to:} \quad 0 \leq \lambda_i \leq C, \quad \sum_{i} \lambda_i y_i = 0$$

**Decision function:** $f(\mathbf{x}) = \sum_{i \in SV} \lambda_i y_i K_{Lin}(\mathbf{x}_i, \mathbf{x}) + b$

**Configuration:**
- `class_weight = 'balanced'`
- `probability = True` (enables Platt scaling for probabilistic outputs)

### 3.3 Polynomial SVM (`svm_poly`)

**Algorithm:** SVM with a degree-3 polynomial kernel to capture non-linear feature interactions.

**Kernel function:**

$$K_{Poly}(\mathbf{x}_i, \mathbf{x}_j) = (\gamma \cdot \mathbf{x}_i^T \mathbf{x}_j + r)^d$$

**Configuration:**
- Degree $d = 3$
- $\gamma = \frac{1}{385 \cdot \text{Var}(\mathbf{X})}$ (sklearn `'scale'` default)
- Coef $r = 0$ (default)
- `class_weight = 'balanced'`

---

## 4. Novel Architecture: WACSK-SVM

### 4.1 Motivation & Problem Statement

Standard kernels have fundamental limitations on wavelet-derived features:

| Kernel | Limitation on Wavelet Features |
|---|---|
| **RBF** ($e^{-\gamma\|\mathbf{x}-\mathbf{y}\|_2^2}$) | L2 norm is dominated by high-kurtosis outliers in detail coefficients $cD_1$, $cD_2$ |
| **Linear** ($\mathbf{x}^T\mathbf{y}$) | Cannot capture non-linear frequency-domain interactions between sensors |
| **Polynomial** ($(\gamma\mathbf{x}^T\mathbf{y}+r)^d$) | Captures interactions but is not robust to scale differences across sensors |

**WACSK-SVM** fuses two complementary kernel families into a single composite kernel matrix.

### 4.2 Architecture: The Composite Kernel

Let $\mathbf{x}, \mathbf{y} \in \mathbb{R}^{385}$ be two standardized feature vectors.

#### Component 1: Laplacian Kernel (Local Robustness via L1 Norm)

$$K_{Lap}(\mathbf{x}, \mathbf{y}) = \exp\left(-\gamma \sum_{j=1}^{385} |x_j - y_j|\right) = \exp\left(-\gamma \|\mathbf{x} - \mathbf{y}\|_1\right)$$

**Why L1?** The Manhattan distance is far more robust to outlier wavelet coefficients than L2. If a single kurtosis feature spikes to an extreme value, L1 treats it as a linear penalty while L2 squares it — catastrophically distorting the similarity measure.

#### Component 2: Polynomial Kernel (Global Cross-Sensor Interactions)

$$K_{Poly}(\mathbf{x}, \mathbf{y}) = (\gamma \cdot \mathbf{x}^T \mathbf{y} + 1)^d$$

**Why Polynomial?** The degree-$d$ polynomial implicitly maps features into a space containing all monomials up to degree $d$. This captures multiplicative interactions like "PS1 energy × TS2 entropy", which are physically meaningful (pressure-temperature coupling in hydraulic faults).

#### The WACSK Composite Kernel

$$\boxed{K_{WACSK}(\mathbf{x}, \mathbf{y}) = \alpha \cdot K_{Lap}(\mathbf{x}, \mathbf{y}) + (1 - \alpha) \cdot K_{Poly}(\mathbf{x}, \mathbf{y})}$$

where $\alpha \in [0, 1]$ controls the balance between local robustness and global interaction modeling.

> [!IMPORTANT]
> **Mercer's Theorem Compliance:** Both $K_{Lap}$ and $K_{Poly}$ are valid positive semi-definite (PSD) kernels. A convex combination of PSD kernels is also PSD. Therefore $K_{WACSK}$ is a valid Mercer kernel and the SVM dual optimization is guaranteed to converge to a global optimum.

### 4.3 Dynamic Gamma Computation

The bandwidth parameter $\gamma$ is computed dynamically from the training data:

$$\gamma = \begin{cases} \frac{1}{d \cdot \text{Var}(\mathbf{X})} & \text{if mode = 'scale'} \\ \frac{1}{d} & \text{if mode = 'auto'} \\ \gamma_{\text{fixed}} & \text{otherwise} \end{cases}$$

where $d = 385$ is the feature dimensionality and $\text{Var}(\mathbf{X})$ is the total variance of the input matrix.

### 4.4 Kernel Matrix Computation

**Training phase:** The precomputed kernel matrix is:

$$\mathbf{K}_{train} \in \mathbb{R}^{1543 \times 1543}, \quad [\mathbf{K}_{train}]_{ij} = K_{WACSK}(\mathbf{x}_i, \mathbf{x}_j)$$

**Test phase:** The cross-kernel matrix is:

$$\mathbf{K}_{test} \in \mathbb{R}^{662 \times 1543}, \quad [\mathbf{K}_{test}]_{ij} = K_{WACSK}(\mathbf{x}_i^{test}, \mathbf{x}_j^{train})$$

### 4.5 SVM Dual Optimization with Precomputed Kernel

The SVM solves the following Lagrangian dual using the precomputed $\mathbf{K}_{train}$:

$$\max_{\boldsymbol{\lambda}} \sum_{i=1}^{N_{train}} \lambda_i - \frac{1}{2} \sum_{i=1}^{N_{train}} \sum_{j=1}^{N_{train}} \lambda_i \lambda_j y_i y_j [\mathbf{K}_{train}]_{ij}$$

$$\text{subject to:} \quad 0 \leq \lambda_i \leq C \quad \text{and} \quad \sum_{i=1}^{N_{train}} \lambda_i y_i = 0$$

**Decision function at test time:**

$$f(\mathbf{x}^{test}) = \sum_{i \in SV} \lambda_i y_i [\mathbf{K}_{test}]_{i} + b$$

where $SV$ denotes the set of support vectors with $\lambda_i > 0$.

### 4.6 Hyperparameter Search Space

The following grid is searched via **3-fold Stratified Cross-Validation** using `GridSearchCV`:

| Parameter | Symbol | Search Values | Total |
|---|---|---|---|
| Regularization | $C$ | {0.1, 1, 10, 100} | 4 |
| Bandwidth | $\gamma$ | {'scale', 0.1, 0.01} | 3 |
| Kernel Mixture | $\alpha$ | {0.2, 0.5, 0.8} | 3 |
| Polynomial Degree | $d$ | {2, 3} | 2 |

**Total configurations per target:** $4 \times 3 \times 3 \times 2 = 72$  
**Total fits per target:** $72 \times 3\ \text{folds} = 216$

### 4.7 Class Balancing

All models use `class_weight = 'balanced'`, which automatically adjusts the per-class penalty:

$$C_k = C \cdot \frac{N_{train}}{K \cdot n_k}$$

where $n_k$ is the number of samples in class $k$ and $K$ is the number of classes.

---

## 5. Evaluation Metrics

All metrics are computed on the held-out test set ($N_{test} = 662$).

### 5.1 Accuracy

$$\text{Accuracy} = \frac{\text{Number of correct predictions}}{N_{test}}$$

### 5.2 Weighted Precision, Recall, F1

For multi-class problems, metrics are computed per-class and then **weighted-averaged** by class support:

$$\text{Precision}_k = \frac{TP_k}{TP_k + FP_k}, \quad \text{Recall}_k = \frac{TP_k}{TP_k + FN_k}$$

$$F1_k = 2 \cdot \frac{\text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$

$$\text{Weighted-}F1 = \sum_{k=1}^{K} \frac{n_k}{N_{test}} \cdot F1_k$$

### 5.3 ROC-AUC (One-vs-Rest)

For multi-class targets, we compute the macro-averaged ROC-AUC using probability outputs from Platt scaling:

$$\text{AUC}_{OvR} = \frac{1}{K} \sum_{k=1}^{K} \text{AUC}(y_k, P(y=k \mid \mathbf{x}))$$

---

## 6. Final Results

### 6.1 Cross-Validation Results (Training Set, 3-Fold CV)

| Target | LogReg | SVM Linear | SVM Poly | **WACSK-SVM** | Winner |
|---|---|---|---|---|---|
| cooler_condition | 0.9987 | 0.9981 | 0.9819 | **0.9987** | Tied (LogReg/WACSK) |
| valve_condition | 0.9994 | 0.9994 | 0.9864 | **0.9987** | LogReg |
| pump_leakage | 0.9196 | 0.9598 | 0.7051 | **0.9598** | Tied (Linear/WACSK) |
| accumulator | 0.8613 | 0.8976 | 0.6487 | **0.9443** | 🏆 **WACSK-SVM** |

### 6.2 Test Set Results (Best Model per Target)

| Target | Best Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| cooler_condition | logreg | 0.9955 | 0.9955 | 0.9955 | 0.9955 | 0.9999 |
| valve_condition | svm_linear | 0.9970 | 0.9970 | 0.9970 | 0.9970 | 0.9999 |
| pump_leakage | svm_linear | 0.9940 | 0.9941 | 0.9940 | 0.9940 | 0.9994 |
| accumulator | **wacsk_svm** | **0.9592** | **0.9596** | **0.9592** | **0.9593** | **0.9976** |

### 6.3 Training Time Comparison

| Target | LogReg | SVM Linear | SVM Poly | WACSK-SVM |
|---|---|---|---|---|
| cooler_condition | 3.02s | 2.71s | 3.50s | 12.60s |
| valve_condition | 0.19s | 0.51s | 1.59s | 11.64s |
| pump_leakage | 0.30s | 1.08s | 1.50s | 11.64s |
| accumulator | 0.31s | 0.97s | 1.68s | 11.97s |

> [!TIP]
> The WACSK-SVM takes ~12 seconds per target because it evaluates 216 model fits (72 hyperparameter combinations × 3 CV folds). This is still extremely fast — the entire 4-target pipeline completes in under **48 seconds**.

---

## 7. End-to-End Pipeline Summary

```mermaid
graph TD
    A["Raw Sensor Files<br/>17 sensors × 2205 cycles"] --> B["Load Data<br/>data_dict: {sensor → (2205, T)}"]
    B --> C["DWT (db4, level=4)<br/>77 coefficient vectors per cycle"]
    C --> D["Statistical Anchoring<br/>5 stats × 77 scales = 385 features"]
    D --> E["Feature Matrix<br/>X ∈ ℝ^(2205 × 385)"]
    E --> F["Train/Test Split (70/30)<br/>X_train: (1543, 385)<br/>X_test: (662, 385)"]
    F --> G["StandardScaler<br/>z-score normalization"]
    G --> H1["LogReg"]
    G --> H2["SVM Linear"]
    G --> H3["SVM Poly (d=3)"]
    G --> H4["WACSK-SVM<br/>GridSearchCV (72 configs × 3 folds)"]
    H1 --> I["3-Fold CV Scoring"]
    H2 --> I
    H3 --> I
    H4 --> I
    I --> J["Select Best Model per Target"]
    J --> K["Evaluate on Test Set<br/>Accuracy, Precision, Recall, F1, ROC-AUC"]
    K --> L["Generate Report & Plots"]
```
