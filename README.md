# Loan Approval Prediction (Java + Weka)

A machine learning pipeline that predicts whether a bank should approve a loan
application, built from scratch in **Java** using the **Weka** ML library —
with a strong focus on model explainability, not just accuracy.

## Why this project

Banks use models like this to speed up loan screening, reduce manual
underwriting work, and manage risk. This project reproduces that workflow
end-to-end: data cleaning → training → evaluation → explainability →
an interactive console dashboard for testing new applications.

## What it does

- Trains and compares **three classifiers**: Logistic Regression (baseline),
  Decision Tree (J48), and Random Forest.
- Evaluates on **precision, recall, F1, and ROC-AUC** — not just accuracy,
  since the dataset is imbalanced (~69% approved / 31% rejected).
- Explains *why* a model makes a decision, using two model-agnostic techniques
  (a Java-native alternative to Python's SHAP):
  - **Permutation importance** — global ranking of which features matter most.
  - **Ablation-based explanation** — for a single applicant, shows how much
    each feature pushed the decision toward approval or rejection.
- Ships with a **console dashboard** to compare models and score new,
  manually entered applications in real time.

## Results

Evaluated on a stratified 80/20 train/test split (491 / 123 rows):

| Model                | Accuracy | Precision | Recall | F1    | ROC-AUC |
|-----------------------|---------:|----------:|-------:|------:|--------:|
| Logistic Regression   | 79.7%    | 0.783     | 0.976  | 0.869 | 0.778   |
| Decision Tree (J48)    | 79.7%    | 0.783     | 0.976  | 0.869 | 0.686   |
| Random Forest          | 76.4%    | 0.786     | 0.906  | 0.842 | 0.742   |

Global feature importance (Random Forest, ROC-AUC drop under permutation):



## Dataset

The classic [Loan Prediction](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
dataset: 614 loan applications with applicant income, co-applicant income,
credit history, education, employment, dependents, property area, and the
approval outcome (`Loan_Status`).

## How to run

**Option 1 — IntelliJ IDEA**
Open the project folder (IntelliJ will detect `pom.xml` and fetch dependencies
automatically), then run `Main.java`.

**Option 2 — Maven CLI**
```bash
mvn package
java -jar target/loan-approval-prediction-jar-with-dependencies.jar

