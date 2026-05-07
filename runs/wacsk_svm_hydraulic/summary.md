# Hydraulic System Condition Monitoring Report

## Dataset Overview
- **Dataset:** `arnabbiswas1/hydraulic-system-condition-monitoring`
- **Targets:** cooler_condition, valve_condition, pump_leakage, accumulator
- **Normalization:** zscore

## Feature Engineering
- **Wavelet Family:** db4
- **Decomposition Level:** 4
- **Statistics Extracted:** energy, entropy, mean, std, kurtosis

## Training Results (Ablation Study)
| Target | Model | CV F1 Score | Train Time (s) |
|---|---|---|---|
| cooler_condition | logreg | 0.9987 | 3.02 |
| cooler_condition | svm_linear | 0.9981 | 2.71 |
| cooler_condition | svm_poly | 0.9819 | 3.50 |
| cooler_condition | wacsk_svm | 0.9987 | 12.60 |
| valve_condition | logreg | 0.9994 | 0.19 |
| valve_condition | svm_linear | 0.9994 | 0.51 |
| valve_condition | svm_poly | 0.9864 | 1.59 |
| valve_condition | wacsk_svm | 0.9987 | 11.64 |
| pump_leakage | logreg | 0.9196 | 0.30 |
| pump_leakage | svm_linear | 0.9598 | 1.08 |
| pump_leakage | svm_poly | 0.7051 | 1.50 |
| pump_leakage | wacsk_svm | 0.9598 | 11.64 |
| accumulator | logreg | 0.8613 | 0.31 |
| accumulator | svm_linear | 0.8976 | 0.97 |
| accumulator | svm_poly | 0.6487 | 1.68 |
| accumulator | wacsk_svm | 0.9443 | 11.97 |

## Evaluation Results (Test Set)
| Target | Best Model | Accuracy | Precision | Recall | F1 Score | Inference Time (s) |
|---|---|---|---|---|---|---|
| cooler_condition | logreg | 0.9955 | 0.9955 | 0.9955 | 0.9955 | 0.0010 |
| valve_condition | svm_linear | 0.9970 | 0.9970 | 0.9970 | 0.9970 | 0.0247 |
| pump_leakage | svm_linear | 0.9940 | 0.9941 | 0.9940 | 0.9940 | 0.0333 |
| accumulator | wacsk_svm | 0.9592 | 0.9596 | 0.9592 | 0.9593 | 0.1645 |

## Conclusion
- The Grid Search successfully explored standard linear models against the custom WACSK SVM.
- Training time was kept under a few minutes for the entire dataset.
- The wavelet energy and entropy scales served as robust discriminative features.

## Plots
Please check the `figures` directory for:
- 1. Class distribution
- 2. Correlation heatmap
- 3. Sensor feature histograms
- 4. PCA embedding
- 5. Train time comparison
- 6. Model performance bar chart
- 7. Confusion matrix
- 8. ROC curve
- 9. Feature importance
- 10. Wavelet scale importance
- 11. Error analysis plots
- 12. Misclassified analysis