# Predicting Employee Turnover for Targeted Retention Strategies

A machine learning project that predicts which employees are likely to leave a company, and groups them by risk so that HR can act early.

It covers the full workflow: data quality checks, exploratory analysis, clustering, handling class imbalance, comparing three models, and turning the predictions into retention strategies.

## Key findings

- **Gradient Boosting was the best of the three models**, with an ROC-AUC of 0.98.
- **Low satisfaction is the strongest sign of turnover.** It has a correlation of -0.35 with leaving.
- **Workload matters at both ends.** Turnover was high among employees with only 2 projects, and rose again at 6 or 7. Those with 3 or 4 projects were the most likely to stay.
- **Employees leave for different reasons.** Those who left fall into three groups, including high performers with very low satisfaction, which may point to burnout.

## Dataset

This project was completed as part of the **Professional Certificate Program in Generative AI, Machine Learning, and Intelligent Automation** by Technology Innovation Hub of IIT Delhi, powered by Simplilearn. The dataset was used for the coursework and is not included in this repository.

It has 14,999 rows and 10 variables. There are no missing values. Removing 3,008 duplicate rows left 11,991 for the analysis.

| Variable | Type |
|---|---|
| Satisfaction level | Numerical |
| Last evaluation score | Numerical |
| Number of projects | Numerical |
| Average monthly hours | Numerical |
| Time spent in the company | Numerical |
| Work accident | Numerical |
| Promotion | Numerical |
| Department (`sales`) | Categorical |
| Salary level (`salary`) | Categorical |
| Left the company (`left`) | Target |

## Approach

1. **Checked the data** for missing values, duplicates and values outside the expected range.
2. **Explored it** through correlations, distributions and project counts.
3. **Clustered the employees who left** with K-means, using satisfaction and last evaluation.
4. **Prepared the data** with one-hot encoding and a stratified 80/20 train-test split.
5. **Balanced the training set** with SMOTE, which creates synthetic examples of the smaller class. The test set was left unchanged.
6. **Trained and compared three models** using 5-fold stratified cross-validation.
7. **Sorted test-set employees into four risk zones** by their predicted probability of leaving.

## Results

### Model comparison

| Model | Cross-validation scores | ROC-AUC |
|---|---|---|
| Logistic Regression | About 0.84 across metrics | 0.80 |
| Random Forest | F1 0.882, recall 0.946 | 0.90 |
| **Gradient Boosting** | **Accuracy 0.966, precision 0.979, recall 0.952, F1 0.965** | **0.98** |

In its confusion matrix, Gradient Boosting had 54 false positives and 34 false negatives.

**Why recall was prioritized:** missing an employee who is about to leave costs the business more than a false alarm, because of replacement costs and lost knowledge.

### Groups of employees who left

| Group | Satisfaction | Evaluation | Possible reason |
|---|---|---|---|
| Dissatisfied, average performers | About 0.41 | About 0.52 | Dissatisfaction |
| Satisfied, high performers | About 0.81 | About 0.91 | Better opportunities or career growth |
| Very dissatisfied, high performers | About 0.11 | About 0.87 | Burnout or severe unhappiness |

## Risk zones and retention strategies

| Zone | Probability of leaving | Suggested action |
|---|---|---|
| Safe (green) | Below 20% | Recognition, career development and work-life balance |
| Low risk (yellow) | 20% to 60% | Manager check-ins, mentorship and flexible work options |
| Medium risk (orange) | 60% to 90% | One-on-one discussions, workload review and career planning |
| High risk (red) | Above 90% | Stay interviews, personal retention plans and executive sponsorship |

Most employees in the test set fall in the Safe Zone, but a significant number are in the High-Risk Zone.

## Limitations

- The predictions should support conversations with employees, not replace them.
- Correlations and clusters show patterns, not proof of why someone left.

## Techniques used

- **Data preparation:** duplicate removal, one-hot encoding with `get_dummies()`, stratified splitting, SMOTE
- **Clustering:** K-means
- **Classification:** Logistic Regression, Random Forest, Gradient Boosting
- **Evaluation:** cross-validation, precision, recall, F1-score, ROC-AUC, confusion matrix
