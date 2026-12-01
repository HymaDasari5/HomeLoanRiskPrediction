# Home Loan Default Risk Prediction

Machine learning project that predicts whether a borrower is likely to default on a home equity loan, using financial, demographic, and credit-related information. Built on the HMEQ dataset to support credit risk assessment.

# Problem Statement

Lenders lose money when borrowers fail to repay. This project builds a binary classification model on historical loan data to identify borrowers at higher risk of default.

Target variable: BAD

1: borrower defaulted
0: borrower did not default
Business Questions
Which borrower characteristics are associated with loan default?
How does credit history influence default risk?
How do loan amount and debt-to-income ratio relate to default?
Can machine learning identify higher-risk borrowers?
How well can the model separate defaulting from non-defaulting borrowers?
Success Criteria
Identify borrowers likely to default
Keep recall high for the default class, to minimize missed defaults
Evaluate with accuracy, precision, recall, F1-score, and ROC-AUC
Perform consistently on unseen data
Dataset

hmeq.csv: home equity loan records with borrower financial and credit-history attributes, plus the BAD default flag.

Place hmeq.csv in the project root before running the notebook.

### Approach
Data understanding and cleaning (missing values, duplicate removal)
Exploratory data analysis: target distribution, numeric histograms, correlation heatmap, categorical and numeric features vs. default
Stratified 80/20 train-test split
Preprocessing with a ColumnTransformer:
Numeric: median imputation + StandardScaler
Categorical: most-frequent imputation + OneHotEncoder
Trained and compared three models, using class_weight="balanced" to handle class imbalance:
Logistic Regression
Decision Tree
Random Forest
Cross-validation to check consistency
Hyperparameter tuning with GridSearchCV (optimized for F1)
Final evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
Feature importance analysis
Saved the final model with Joblib (hmeq_final_model.pkl) and tested it on unseen borrower records
Results
Model	Accuracy	Precision	Recall	F1 Score	ROC-AUC
Logistic Regression	fill in	fill in	fill in	fill in	fill in
Decision Tree	fill in	fill in	fill in	fill in	fill in
Random Forest	fill in	fill in	fill in	fill in	fill in

Final model: fill in (tuned), with test F1 of fill in and ROC-AUC of fill in

Top features driving default: fill in

Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib

#### How to Run
bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
jupyter notebook HomeloanRiskPrediction_code.ipynb
Using the Saved Model
python
import joblib
import pandas as pd

model = joblib.load("hmeq_final_model.pkl")
new_borrowers = pd.read_csv("new_borrowers.csv")  # same columns as hmeq.csv, without BAD
predictions = model.predict(new_borrowers)
Project Structure
├── HomeloanRiskPrediction_code.ipynb
├── hmeq.csv
├── hmeq_final_model.pkl
└── README.md
Author

Hyma Dasari B.Tech in Computer Science and Engineering, Acharya Nagarjuna University
