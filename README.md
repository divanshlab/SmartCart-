# SmartCart — Market Basket Analysis

A beginner-friendly, portfolio-ready Association Rule Learning website built with Python, Pandas, MLxtend and Streamlit.

## Features
- Built-in sample grocery transaction dataset
- Upload your own transaction CSV
- Data cleaning (missing values, whitespace, duplicate transaction-item rows)
- Apriori frequent itemset mining
- Association rules with Support, Confidence and Lift
- Product recommendation finder
- Charts, tables and CSV downloads

## 1. Requirements
- Python 3.9 or newer
- VS Code
- Internet connection for the first-time package installation

## 2. Open in VS Code
1. Extract `SmartCart_Market_Basket_Analysis.zip`.
2. Open VS Code.
3. Select **File → Open Folder**.
4. Choose the extracted `SmartCart_Market_Basket_Analysis` folder.

## 3. Create a virtual environment (recommended)

Open the VS Code terminal (`Terminal → New Terminal`) and run:

### Windows
```bash
py -m venv .venv
.venv\\Scripts\\activate
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\\Scripts\\Activate.ps1
```

## 4. Install libraries
```bash
pip install -r requirements.txt
```

## 5. Run the website
```bash
streamlit run app.py
```
Streamlit will open the website in your browser, usually at `http://localhost:8501`.

## 6. Use your own dataset
Upload a CSV with exactly these column names:
- `TransactionID` — transaction / invoice identifier
- `Item` — one purchased product per row

Example:
```csv
TransactionID,Item
1001,bread
1001,butter
1002,milk
1002,bread
```

Each row represents one item in a transaction. If your source data has all items in one cell, split it into one item per row before uploading.

## Project structure
```text
SmartCart_Market_Basket_Analysis/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── groceries_sample.csv
```

## Important interpretation
- **Support:** fraction of all transactions containing an itemset.
- **Confidence:** fraction of transactions containing the antecedent that also contain the consequent.
- **Lift:** confidence divided by the consequent's overall support. Lift > 1 suggests a positive association.
- Association does not prove causation.

## Deployment
You can deploy this Streamlit app using Streamlit Community Cloud:
1. Push this project folder to a GitHub repository.
2. Open https://share.streamlit.io/
3. Sign in with GitHub and select your repository.
4. Set the main file path to `app.py`.
5. Deploy.

Keep `requirements.txt` in the repository root.
