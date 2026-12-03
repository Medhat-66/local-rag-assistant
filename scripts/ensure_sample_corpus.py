"""Create the bundled sample corpus if a fresh checkout has no readable notes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_docs"
SAMPLES = {
    "ai_ml_study_notes.md": """# AI and Machine Learning Study Notes

## Supervised learning
Supervised learning learns a mapping from input features to labeled targets. Classification predicts discrete classes; regression predicts continuous values. A model is trained on a training split and evaluated on held-out data. Data leakage happens when information unavailable at prediction time influences training or evaluation, producing overly optimistic metrics.

## Evaluation and validation
Accuracy is the fraction of correct predictions and can mislead on imbalanced data. Precision is true positives divided by predicted positives; recall is true positives divided by actual positives. F1 is their harmonic mean. Cross-validation estimates performance across folds; keep a final test set untouched until model selection is complete.

## Regularization and optimization
Overfitting means fitting training noise and generalizing poorly. L1 regularization can drive coefficients to zero; L2 penalizes large coefficients. Gradient descent updates parameters opposite the loss gradient. A learning rate that is too large can diverge; one that is too small makes training slow.

Fit preprocessing on training data only. Standardization subtracts the training mean and divides by training standard deviation. Learn imputation rules from training data to avoid leakage.
""",
    "deep_learning_reference.txt": """DEEP LEARNING REFERENCE

Neural networks contain layers of parameterized transformations. Backpropagation applies the chain rule to compute loss gradients with respect to parameters. An optimizer uses those gradients to update weights.

Convolutional neural networks use local filters and shared weights, making them useful for spatial data such as images. Recurrent networks pass a state across sequence time steps. Transformers use self-attention to weigh relationships between tokens; positional information is added because attention alone does not encode token order.

Dropout randomly masks activations during training as regularization. Batch normalization uses batch statistics to normalize intermediate activations during training.
""",
    "data_science_guide.md": """# Practical Data Science Guide

## Exploratory data analysis
EDA summarizes distributions, missingness, outliers, and relationships before modeling. Check units, duplicates, and collection methods. Correlation describes association, not causation.

## Data splitting and reproducibility
Split data before fitting learned transformations. For time series, use chronological splits so future observations do not leak into training. A fixed random seed helps reproduce randomized experiments, but exact reproducibility can depend on software and hardware. Record dataset versions, assumptions, and metrics.

## Responsible use
Report uncertainty and limitations with headline metrics. Model performance may vary across subgroups or after distribution change. Monitor data quality after deployment; predictive association alone does not establish a causal effect.
""",
}

RAW.mkdir(parents=True, exist_ok=True)
existing = [p for p in RAW.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}]
if existing:
    print(f"Found {len(existing)} existing source document(s); left them unchanged.")
else:
    for name, content in SAMPLES.items():
        (RAW / name).write_text(content, encoding="utf-8")
    print(f"Created {len(SAMPLES)} reproducible sample documents in {RAW}.")
