Loan Approval Prediction — Python Desktop Working Model

-->Project contents:
- `app.py` — Tkinter desktop application (no website/browser required)
- `loan_dataset_10000.csv` — generated 10,000-row synthetic dataset
- `decision_tree.joblib` — trained Decision Tree pipeline
- `logistic_regression.joblib` — trained Logistic Regression pipeline
- `model_metrics.json` — test-set metrics and confusion matrices
- `train_model.py` — script to retrain both models
- `requirements.txt` — Python dependencies

-->Run on Windows:
1. Install Python 3.10 or newer. During installation, tick 'Add Python to PATH'.
2. Extract this ZIP file.
3. Open the extracted folder in File Explorer.
4. Click the folder address bar, type `cmd`, and press Enter.
5. Run:
   ```
   py -m pip install -r requirements.txt
   py app.py
   ```
The desktop app should open in a separate window. It does not need a browser.

-->Retrain models:
If you change the CSV dataset, run:
```
py train_model.py
```
Then start the app again:
```
py app.py
```

-->Dataset fields:
The CSV contains 15 input features and one target:
- Applicant_Income
- Coapplicant_Income
- Credit_Score
- Debt_to_Income_Ratio
- Loan_Amount
- Loan_Tenure_Years
- Existing_Loans
- Previous_Loan_Defaults
- Payment_History
- Employment_Stability_Years
- Monthly_Expenses
- Savings_Balance
- EMI_to_Income_Ratio
- Loan_Purpose
- Collateral_Value
- Loan_Status (target: 1 = Approved, 0 = Rejected)

-->Important academic note:
The CSV is synthetically generated for a classroom demonstration. Its approved/rejected class balance is calibrated to approximately match the 65.55% approved and 34.45% rejected distribution stated in the presentation. It is not a real bank dataset and does not reproduce the exact experimental results in the research paper. The metrics displayed in the app are calculated from this generated dataset's stratified 80:20 split. This is an educational prototype, not a real lending decision system.
