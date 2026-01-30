# AIML-intern-task-9-random-forest-credit-card-fraud-detection
Ensemble learning and handling imbalanced data

## Dataset ##
Primary: Kaggle Credit Card Fraud Dataset - fraud_data.csv

## New Installation ##
>>> pip install imbalanced-learn

## Actions Performed ##
1. Load dataset and check fraud vs non-fraud counts to understand imbalance.
2. Separate features and target column and remove non-useful identifiers.
3. Split dataset using stratified sampling so fraud ratio stays similar in train and test.
4. Train a baseline model like Logistic Regression for comparison.
5. Train Random Forest model with parameters like n_estimators=100.
6. Predict and evaluate using precision, recall, F1-score instead of accuracy.
7. Plot feature importance to identify key fraud indicators.
8. Compare Random Forest performance against baseline model.
9. Save best model using joblib for reuse.

## Deliverables ##
Notebook: credit_card_fraud_detection.ipynb
Feature importance plot: feature_importance_plot.png
Saved model (.pkl): best_fraud_model.pkl
