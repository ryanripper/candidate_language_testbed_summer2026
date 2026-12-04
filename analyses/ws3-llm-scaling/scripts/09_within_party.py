"""
09_within_party.py — EXPLORATORY (post-unseal, not pre-registered).

Within-party axis recovery for the WS3 instruments. The pooled correlations
in validation_results.csv are dominated by the separation between parties
(planted ideology is bimodal by party), so this script reports Pearson r and
Spearman rho against planted ideology separately for Democrats and
Republicans on the 150-candidate pilot.

Reads outputs/unsealed_pack.parquet (written by 06_unseal_validate.py);
sealed_truth is NOT re-read. Writes outputs/within_party_r.csv.
word2vec is not included because its scores are not in the pack.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parents[1] / "outputs"
pack = pd.read_parquet(OUT / "unsealed_pack.parquet")

INSTRUMENTS = {
    "Behavioral: mean retweet-source ideology (split A)": "behav_A",
    "TF-IDF+SVD PC1 (frozen)": "tfidf_score",
    "LLM ask-and-average (pilot)": "llm_score",
    "WS1 Tier A Model2Vec axis": "ws1_score",
}

rows = []
for name, col in INSTRUMENTS.items():
    for party in ["ALL", "D", "R"]:
        sub = pack if party == "ALL" else pack[pack.party == party]
        sub = sub[[col, "true_ideology"]].dropna()
        rows.append({
            "instrument": name, "party": party, "n": len(sub),
            "pearson_r": stats.pearsonr(sub[col], sub.true_ideology)[0],
            "spearman_rho": stats.spearmanr(sub[col], sub.true_ideology)[0],
        })
res = pd.DataFrame(rows)
res.to_csv(OUT / "within_party_r.csv", index=False)
print(res.round(3).to_string(index=False))
