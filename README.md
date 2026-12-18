# Banking & Loan Analytics — FinSight

A responsive front-end portfolio project for exploring a sample lending portfolio, monitoring NPL indicators and assessing indicative borrower risk.

## Features
- Portfolio KPIs, risk distribution and credit-score segmentation
- Searchable sample loan register and risk-segment filter
- Interactive borrower risk assessment demo
- Python model-training script (Logistic Regression) using the included synthetic dataset

## Run the dashboard
Open `index.html` in a browser or use VS Code Live Server. No build step is required.

## Train the model
```bash
cd python
pip install -r requirements.txt
python train_model.py
```
The script trains and evaluates a Logistic Regression model and saves `loan_default_model.joblib` in the python folder.

## Data & limitations
`data/loan_applications.csv` is synthetic demonstration data, not real customer information. The web risk calculator is a transparent rule-based illustration; it is not connected to the Python model and must not be used for actual credit decisions. Metrics in the dashboard are illustrative.

## Stack
HTML, CSS, JavaScript, Python, pandas, scikit-learn.
