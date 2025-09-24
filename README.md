# Milestone 1 — Spam Filtering Email System

This repo is a ready-to-run template for your assignment. It includes a Jupyter notebook, three ML classifiers (Logistic Regression, Linear Regression-as-classifier, Perceptron), unit tests, and a 5-slide PowerPoint deck with live metrics.

## Quick Start
1. Create & activate a virtual env (optional)
2. Install requirements: `pip install -r requirements.txt`
3. Run the notebook: `jupyter notebook Spam_Filtering_Milestone1.ipynb`
4. Train from CLI (apps):
   - `python logistic_classifier.py --train data/spam.csv --model artifacts/logistic.joblib`
   - `python linear_classifier.py   --train data/spam.csv --model artifacts/linear.joblib`
   - `python perceptron_classifier.py --train data/spam.csv --model artifacts/perceptron.joblib`
5. Predict:
   - `echo "free claim now" | python logistic_classifier.py --predict - --model artifacts/logistic.joblib`

Folder layout and details are in the notebook.
