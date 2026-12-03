# AI and Machine Learning Study Notes

## Supervised learning
Supervised learning learns a mapping from input features to labeled targets. Classification predicts discrete classes, while regression predicts continuous values. A model is trained on a training split and evaluated on held-out data. Data leakage happens when information unavailable at prediction time influences training or evaluation, producing overly optimistic metrics.

## Evaluation and validation
Accuracy is the fraction of correct predictions and can be misleading on imbalanced datasets. Precision is true positives divided by predicted positives; recall is true positives divided by actual positives. The F1 score is their harmonic mean. Use a stratified split when class proportions should be preserved. Cross-validation estimates performance across multiple folds; keep a final test set untouched until model selection is complete.

## Regularization and optimization
Overfitting occurs when a model fits training noise and generalizes poorly. L1 regularization can drive some coefficients to zero; L2 regularization penalizes large coefficients. Gradient descent updates parameters in the direction opposite the loss gradient. The learning rate controls step size: too large can diverge, while too small makes training slow.

## Feature preparation
Fit preprocessing transformations only on training data, then apply the fitted transformation to validation and test data. Standardization subtracts the training mean and divides by training standard deviation. Missing values may be imputed, but the imputation rule must be learned from training data to avoid leakage.
