## Bank Customer Churn Prediction

# What this is
A machine learning project that predicts which credit card customers are likely to churn (attrite), and identifies the strongest behavioral drivers behind churn, built on exploratory data analysis and two classification models.

# Why I built it
I wanted to understand what actually predicts customer churn in a financial services context, not just describe the data, but build a model that could realistically flag at-risk customers before they leave.

# What I used
- Python (pandas, numpy, seaborn, matplotlib)
- scikit-learn (Logistic Regression, Random Forest, model evaluation)
- Dataset: [Credit Card Customers dataset](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) (public, Kaggle) — 10,127 customers, 20 features

# What I found
- **Random Forest outperformed Logistic Regression**: ROC-AUC of 0.974 vs 0.921
- On the churned class specifically: **85% recall, 78% precision** (Random Forest) - catches most at-risk customers with relatively few false alarms
- **The strongest predictors of churn are behavioral, not demographic**: transaction count, transaction amount, revolving balance, and the change in transaction activity between quarters — not age, income, or education
- This means churn can realistically be flagged *before* a customer cancels, based on a slowdown in card usage

# How it works
1. **EDA** - explored age, income, education, card category, and revolving balance against churn
2. **Preprocessing** - encoded categorical variables, split data 80/20 (stratified, given the ~16% churn rate)
3. **Modeling** - trained Logistic Regression and Random Forest, both with `class_weight="balanced"` to handle class imbalance
4. **Evaluation** - used precision, recall, F1, and ROC-AUC (not just accuracy, since a model predicting "no churn" for everyone would already score ~84% accuracy while being useless)
5. **Feature importance** - extracted and visualized the top drivers from the Random Forest model

# Results

| Model | ROC-AUC | Precision (Attrited) | Recall (Attrited) | F1 (Attrited) |
|---|---|---|---|---|
| Logistic Regression | 0.921 | 0.53 | 0.82 | 0.64 |
| Random Forest | 0.974 | 0.78 | 0.85 | 0.82 |

![Feature Importance](feature_importance.png)
![ROC Curve](roc_curve.png)
![Confusion Matrices](confusion_matrices.png)

# Limitations
- Public, pre-cleaned dataset - real-world data would need more extensive cleaning and may not have such a clean 16% churn rate
- Feature importance shows *what* predicts churn, not necessarily *why* - causal claims would need further analysis
- Models weren't extensively tuned (no grid search/cross-validation) - performance could likely improve further

# Business Recommendations
1. Monitor transaction activity (count & amount) as an early warning signal for churn risk
2. Target customers with lower revolving balances with proactive retention offers
3. Flag customers with declining transaction counts quarter-over-quarter for a "declining engagement" campaign
4. Use demographic factors (education, income) for messaging/personalization, not for risk scoring - they had low predictive importance

# Files in this repo
- `Bank_Churn_Prediction.ipynb` — full notebook (EDA → preprocessing → modeling → results)
- `BankChurners.csv` — dataset
- `feature_importance.png`, `roc_curve.png`, `confusion_matrices.png` — key result visuals

# Links
- LinkedIn post: 
