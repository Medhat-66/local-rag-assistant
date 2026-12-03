# Practical Data Science Guide

## Exploratory data analysis
Exploratory data analysis (EDA) summarizes distributions, missingness, outliers, and relationships before modeling. Check units, duplicate records, and how data was collected. A correlation describes association, not causation. Visualizations should make scales and sample sizes clear.

## Data splitting and reproducibility
Split data before fitting learned transformations. For time series, use chronological splits so future observations do not leak into training. Fixing a random seed helps reproduce randomized experiments, but exact reproducibility can still depend on library versions and hardware. Record dataset versions, assumptions, and evaluation metrics.

## Communication and responsible use
Report uncertainty and limitations alongside headline metrics. A model's performance may vary across subgroups or after the data distribution changes. Monitor data quality and model behavior after deployment. Do not treat a predictive association as evidence of a causal effect without an appropriate causal design.
