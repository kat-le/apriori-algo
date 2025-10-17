# Apriori Association Rules & Next-Item Prediction

Market-basket mining with the **Apriori** algorithm on retail orders.  
Trains rules from `TRAIN-ARULES.csv` and predicts the **next likely item** for each basket in `testarules.csv`.

## 🔧 Setup: Requirements

The script expects two CSVs in the repo root:

- **TRAIN-ARULES.csv**
- **testarules.csv**

- Python **3.8+**
- Packages: `pandas`, `numpy`, `apyori`

### (Optional) Virtual environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```
## Install dependencies
```bash
python -m pip install --upgrade pip
pip install pandas numpy apyori
```

## ▶️ Run

The script reads fixed filenames in the repo root (TRAIN-ARULES.csv, testarules.csv):
```bash
python cmpe256_arm.py
```

What you’ll see:

- Preview of the first 5 transactions
- Total transactions, e.g. (1418, 'transactions')
- Count of frequent itemsets 
- Number of association itemsets: <N>
- A few sample rules (LHS ⇒ RHS) with Support / Confidence / Lift
- Per-basket predictions and a predictions.csv file

## 🧾 Output: predictions.csv

Columns:
- row_id — row index in the test file
- basket_input — items from the test row
- predicted_item — single recommended next item
- confidence, lift, support_full_itemset
- matched_antecedent — subset of the basket that triggered the rule
- full_itemset — antecedent ∪ consequent for that rule
