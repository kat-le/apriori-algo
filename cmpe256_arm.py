# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from apyori import apriori
from itertools import combinations

def _canon(x):
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.lower() == "nan":
        return ""
    return " ".join(s.split()).lower()

def _find_col(df, candidates):
    cmap = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cmap:
            return cmap[cand.lower()]
    return None

def _all_nonempty_subsets(items):
    items = sorted(set(items))
    out = []
    for r in range(1, len(items) + 1):
        for comb in combinations(items, r):
            out.append(frozenset(comb))
    return out

# TRAIN
store_data = pd.read_csv('TRAIN-ARULES.csv')
#print(store_data.head())

order_col = "order_id"
item_col  = "product_name"

tmp = store_data[[order_col, item_col]].copy()
tmp[order_col] = tmp[order_col].astype(str).str.strip()
tmp[item_col]  = tmp[item_col].map(_canon)
tmp = tmp[(tmp[item_col] != "") & (~tmp[order_col].isna())]

records = (
    tmp.groupby(order_col)[item_col]
    .apply(lambda s: sorted(set(s.tolist())))
    .tolist()
)

#print(records[:5])
#print((len(records), "transactions"))

#Use Apriori algortihm and display count of the frequent item sets that meet the min_support
association_rules = apriori(records, min_support=0.0045, min_confidence=0.2, min_lift=1.0, min_length=2)
association_results = list(association_rules)

print("\nNumber of association itemsets:", len(association_results))
print("items\n")

# Print some association rules 
shown = 0
for item in association_results:
    # item.items -> full itemset, item.support -> its support
    for stat in item.ordered_statistics:
        base = list(stat.items_base)
        add  = list(stat.items_add)
        if len(base) == 0 or len(add) == 0:
            continue
        pair = set(stat.items_base) | set(stat.items_add)  
        print(pair)
        items = [x for x in pair]                         
        print("Rule: " + ", ".join(base) + " -> " + ", ".join(add))
        print("Support: " + str(item.support))
        print("Confidence: " + str(stat.confidence))
        print("Lift: " + str(getattr(stat, "lift", np.nan)))
        print("-----")
        shown += 1
        if shown >= 10:
            break
    if shown >= 10:
        break

print("DONE****")
print(len(association_results))

# Build simple rule index (antecedent -> ranked consequents)
rule_index = {}
for item in association_results:
    full_support = float(item.support)
    full_itemset = frozenset(item.items)
    for stat in item.ordered_statistics:
        base = frozenset(stat.items_base)
        add  = frozenset(stat.items_add)
        if len(base) == 0 or len(add) != 1:
            continue
        pred_item = list(add)[0]
        conf = float(stat.confidence)
        lift = float(getattr(stat, "lift", np.nan))
        rule_index.setdefault(base, []).append((pred_item, conf, lift, full_support, full_itemset))

for ant in rule_index:
    rule_index[ant].sort(key=lambda t: (t[1], t[2], t[3]), reverse=True)

print("Antecedents in rule index:", len(rule_index))

# TEST: read testarules.csv and form baskets
test_df = pd.read_csv("testarules.csv")

wide_cols = [c for c in test_df.columns if c.lower().startswith("item")]
test_baskets = []

if len(wide_cols) > 0:
    dfw = test_df[wide_cols].copy()
    for _, row in dfw.iterrows():
        basket = [_canon(v) for v in row.values if _canon(v) != ""]
        test_baskets.append(sorted(set(basket)))
else:
    # try long format with same exact columns
    if set(["order_id", "product_name"]).issubset(set(test_df.columns.str.lower())):
        # normalize column names to exact
        cols_map = {c.lower(): c for c in test_df.columns}
        tt = test_df[[cols_map["order_id"], cols_map["product_name"]]].copy()
        tt[cols_map["order_id"]] = tt[cols_map["order_id"]].astype(str).str.strip()
        tt[cols_map["product_name"]] = tt[cols_map["product_name"]].map(_canon)
        tt = tt[(tt[cols_map["product_name"]] != "") & (~tt[cols_map["order_id"]].isna())]
        test_baskets = tt.groupby(cols_map["order_id"])[cols_map["product_name"]].apply(lambda s: sorted(set(s.tolist()))).tolist()
    else:
        # fallback: treat each row as a basket
        for _, row in test_df.iterrows():
            basket = [_canon(v) for v in row.values if _canon(v) != ""]
            if basket:
                test_baskets.append(sorted(set(basket)))

print("Total test baskets:", len(test_baskets))
for i, b in enumerate(test_baskets[:5]):
    print(f"Test basket {i}:", b)

# Predict next item (top-1) per basket using rule_index
pred_rows = []
for i, basket in enumerate(test_baskets):
    basket = sorted(set([_canon(x) for x in basket if _canon(x) != ""]))
    if not basket:
        pred_rows.append({
            "row_id": i,
            "basket_input": "",
            "predicted_item": "",
            "confidence": np.nan,
            "lift": np.nan,
            "matched_antecedent": "",
            "full_itemset": "",
            "support_full_itemset": np.nan
        })
        continue

    candidates = []
    for subset in _all_nonempty_subsets(basket):
        if subset in rule_index:
            for (pitem, conf, lift, supp, full_iset) in rule_index[subset]:
                if pitem in basket:
                    continue
                candidates.append((pitem, conf, lift, supp, full_iset, subset))

    # dedupe by predicted item, keep best by (conf, lift, support)
    best = {}
    for (pitem, conf, lift, supp, full_iset, subset) in candidates:
        if pitem not in best or (conf, lift, supp) > (best[pitem][1], best[pitem][2], best[pitem][3]):
            best[pitem] = (pitem, conf, lift, supp, full_iset, subset)

    if best:
        top = sorted(best.values(), key=lambda t: (t[1], t[2], t[3]), reverse=True)[0]
        pitem, conf, lift, supp, full_iset, subset = top
        pred_rows.append({
            "row_id": i,
            "basket_input": ", ".join(basket),
            "predicted_item": pitem,
            "confidence": conf,
            "lift": lift,
            "matched_antecedent": ", ".join(sorted(list(subset))),
            "full_itemset": ", ".join(sorted(list(full_iset))),
            "support_full_itemset": supp
        })
        print(f"Prediction for basket {i}: {basket} -> {pitem} (conf={conf:.3f}, lift={lift:.3f})")
    else:
        pred_rows.append({
            "row_id": i,
            "basket_input": ", ".join(basket),
            "predicted_item": "",
            "confidence": np.nan,
            "lift": np.nan,
            "matched_antecedent": "",
            "full_itemset": "",
            "support_full_itemset": np.nan
        })
        print(f"Prediction for basket {i}: {basket} -> (no rule match)")

# Save predictions
pd.DataFrame(pred_rows).to_csv("predictions.csv", index=False)
print("\nWrote predictions to predictions.csv")

