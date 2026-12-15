"""
Process-mining + ML analysis of the PR event log.

Setup (once):
    pip install pm4py scikit-learn pandas numpy

Run (from the folder that contains the data/ folder made by pull_pr_events.py):
    python analyze_process.py

Reads : data/events.csv, data/cases.csv
Writes: data/powerbi/*.csv   (load these into Power BI)
        and prints headline numbers you can use in your README / resume.

Note: PM4Py is licensed AGPL v3. That is fine for a personal / open-source
portfolio project. Mention the library in your README.
"""
import argparse
import os

import numpy as np
import pandas as pd
import pm4py
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

IDEAL_PATH = ["PR opened", "Review: approved", "Merged"]
SLOW_DAYS = 7


def load(data_dir):
    ev = pd.read_csv(os.path.join(data_dir, "events.csv"))
    ca = pd.read_csv(os.path.join(data_dir, "cases.csv"))
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], utc=True, format="mixed")
    for col in ["created_at", "closed_at", "merged_at"]:
        ca[col] = pd.to_datetime(ca[col], utc=True, format="mixed")
    for df, col in [(ev, "actor_is_bot"), (ca, "author_is_bot")]:
        df[col] = df[col].astype(str).str.lower().eq("true")
    return ev, ca


def clean(ev, ca):
    """Drop bot-authored PRs and bot actions; drop the duplicate 'Closed' that
    GitHub can record at the same moment as a merge."""
    keep = set(ca.loc[~ca["author_is_bot"], "case_id"])
    ev = ev[ev["case_id"].isin(keep) & ~ev["actor_is_bot"]].copy()
    ca = ca[ca["case_id"].isin(keep)].copy()

    merged_ts = ev[ev["activity"] == "Merged"].groupby("case_id")["timestamp"].min()
    closed = ev["activity"] == "Closed"
    ev["_m"] = ev["case_id"].map(merged_ts)
    dup = closed & ev["_m"].notna() & ((ev["timestamp"] - ev["_m"]).abs() <= pd.Timedelta(seconds=10))
    ev = ev[~dup].drop(columns="_m")
    ev = ev.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    return ev, ca


def case_table(ev, ca):
    ca = ca.copy()
    ca["end_at"] = ca["merged_at"].fillna(ca["closed_at"])
    ca["is_merged"] = ca["merged_at"].notna()
    ca["is_finished"] = ca["end_at"].notna()
    ca["cycle_days"] = (ca["end_at"] - ca["created_at"]).dt.total_seconds() / 86400

    # first response = first review action by someone other than the author
    rev = ev[ev["activity"].str.startswith("Review:")].merge(ca[["case_id", "author"]], on="case_id")
    rev = rev[rev["actor"] != rev["author"]].sort_values(["case_id", "timestamp"])
    first = rev.groupby("case_id").first()[["timestamp", "activity"]]
    first.columns = ["first_response_at", "first_response_activity"]
    ca = ca.merge(first, on="case_id", how="left")
    ca["first_response_hours"] = (ca["first_response_at"] - ca["created_at"]).dt.total_seconds() / 3600
    ca["has_response"] = ca["first_response_at"].notna()

    ca["changes_requested_rounds"] = ca["case_id"].map(
        ev[ev["activity"] == "Review: changes requested"].groupby("case_id").size()).fillna(0).astype(int)
    ca["n_review_events"] = ca["case_id"].map(
        ev[ev["activity"].str.startswith("Review:")].groupby("case_id").size()).fillna(0).astype(int)
    ca["has_rework"] = ca["changes_requested_rounds"] > 0
    ca["size_lines"] = ca["additions"] + ca["deletions"]

    # variants (collapse repeats of the same activity so loops stay readable)
    def path(acts):
        out = []
        for a in acts:
            if not out or out[-1] != a:
                out.append(a)
        return " > ".join(out)
    ca["variant"] = ca["case_id"].map(ev.groupby("case_id")["activity"].apply(lambda s: path(list(s))))
    ca["follows_ideal_path"] = ca["variant"].eq(" > ".join(IDEAL_PATH))

    ca["created_date"] = ca["created_at"].dt.date
    ca["created_hour"] = ca["created_at"].dt.hour
    ca["created_dow"] = ca["created_at"].dt.dayofweek
    ca = ca.sort_values("created_at")
    ca["author_prior_prs"] = ca.groupby("author").cumcount()
    ca["slow_merge"] = np.where(ca["is_merged"], (ca["cycle_days"] > SLOW_DAYS).astype(int), np.nan)
    return ca


def mine_process(ev):
    """PM4Py: directly-follows graph with frequencies and waiting times."""
    df = pm4py.format_dataframe(ev, case_id="case_id", activity_key="activity",
                                timestamp_key="timestamp")
    freq, start_acts, end_acts = pm4py.discover_dfg(df)
    mean_wait, _, _ = pm4py.discover_performance_dfg(df, perf_aggregation_key="mean")
    med_wait, _, _ = pm4py.discover_performance_dfg(df, perf_aggregation_key="median")
    rows = []
    for (a, b), n in freq.items():
        rows.append({"from_activity": a, "to_activity": b, "count": n,
                     "mean_wait_hours": mean_wait.get((a, b), np.nan) / 3600,
                     "median_wait_hours": med_wait.get((a, b), np.nan) / 3600})
    tr = pd.DataFrame(rows).sort_values("count", ascending=False)
    tr["total_wait_hours"] = tr["count"] * tr["mean_wait_hours"]  # where the time piles up
    return tr, start_acts, end_acts


def variants_table(ca):
    v = (ca.groupby("variant")
           .agg(cases=("case_id", "count"), median_cycle_days=("cycle_days", "median"),
                merged_share=("is_merged", "mean"))
           .reset_index().sort_values("cases", ascending=False))
    v["share_of_cases"] = v["cases"] / v["cases"].sum()
    v["variant_id"] = ["V%03d" % (i + 1) for i in range(len(v))]
    return v


def predict_slow_merges(ca):
    """Predict 'merge takes > 7 days' using only facts known at first response."""
    d = ca[ca["is_merged"]].copy()
    d["first_response_hours"] = d["first_response_hours"].fillna(-1)
    d["first_was_changes_req"] = (d["first_response_activity"] == "Review: changes requested").astype(int)
    d["first_was_approval"] = (d["first_response_activity"] == "Review: approved").astype(int)
    d["log_size"] = np.log1p(d["size_lines"])
    feats = ["log_size", "changed_files", "first_response_hours", "has_response",
             "first_was_changes_req", "first_was_approval", "author_prior_prs",
             "created_hour", "created_dow"]
    d = d.sort_values("created_at")
    cut = int(len(d) * 0.8)                       # time-based split: train on older, test on newer
    tr, te = d.iloc[:cut], d.iloc[cut:]
    model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=250, random_state=0)
    model.fit(tr[feats].astype(float), tr["slow_merge"].astype(int))
    p_te = model.predict_proba(te[feats].astype(float))[:, 1]
    auc = roc_auc_score(te["slow_merge"].astype(int), p_te) if te["slow_merge"].nunique() > 1 else np.nan
    pi = permutation_importance(model, te[feats].astype(float), te["slow_merge"].astype(int),
                                scoring="roc_auc", n_repeats=10, random_state=0)
    imp = pd.DataFrame({"feature": feats, "importance": pi.importances_mean}).sort_values(
        "importance", ascending=False)
    scores = d[["case_id"]].copy()
    scores["slow_merge_probability"] = model.predict_proba(d[feats].astype(float))[:, 1]
    return auc, imp, scores, len(tr), len(te), te["slow_merge"].mean()


def whatif_table(ca):
    """Median cycle time by first-response speed, for the Power BI what-if page."""
    d = ca[ca["is_merged"] & ca["has_response"]].copy()
    bins = [0, 4, 24, 72, 168, np.inf]
    labels = ["< 4 h", "4-24 h", "1-3 days", "3-7 days", "> 7 days"]
    d["first_response_band"] = pd.cut(d["first_response_hours"], bins=bins, labels=labels, right=False)
    return (d.groupby("first_response_band", observed=True)
              .agg(cases=("case_id", "count"), median_cycle_days=("cycle_days", "median"),
                   slow_share=("slow_merge", "mean")).reset_index())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    out = os.path.join(args.data, "powerbi")
    os.makedirs(out, exist_ok=True)

    ev, ca = load(args.data)
    n_raw = len(ca)
    ev, ca = clean(ev, ca)
    cases = case_table(ev, ca)
    trans, start_acts, end_acts = mine_process(ev)
    variants = variants_table(cases)
    auc, imp, scores, n_tr, n_te, base = predict_slow_merges(cases)
    whatif = whatif_table(cases)
    cases = cases.merge(scores, on="case_id", how="left")
    cases = cases.merge(variants[["variant", "variant_id"]], on="variant", how="left")

    cases.drop(columns=["first_response_at"]).to_csv(os.path.join(out, "case_metrics.csv"), index=False)
    ev.to_csv(os.path.join(out, "events_clean.csv"), index=False)
    trans.to_csv(os.path.join(out, "transitions.csv"), index=False)
    variants.to_csv(os.path.join(out, "variants.csv"), index=False)
    imp.to_csv(os.path.join(out, "feature_importance.csv"), index=False)
    whatif.to_csv(os.path.join(out, "first_response_whatif.csv"), index=False)

    fin = cases[cases["is_merged"]]
    print("\n===== HEADLINE NUMBERS (use only these real values on your resume) =====")
    print(f"PRs analysed (bots removed): {len(cases)} of {n_raw}; events: {len(ev)}")
    print(f"Process variants: {len(variants)}; top variant covers {variants['share_of_cases'].iloc[0]:.0%} of cases")
    print(f"Merged PRs: {len(fin)}; median cycle time {fin['cycle_days'].median():.1f} days; "
          f"{(fin['cycle_days'] > SLOW_DAYS).mean():.0%} take > {SLOW_DAYS} days")
    print(f"Cases with rework (changes requested): {cases['has_rework'].mean():.0%}")
    print(f"Cases following the ideal path {' > '.join(IDEAL_PATH)}: {cases['follows_ideal_path'].mean():.0%}")
    print(f"Median first response: {cases['first_response_hours'].median():.1f} hours "
          f"({cases['has_response'].mean():.0%} of PRs get one)")
    top = trans.sort_values("total_wait_hours", ascending=False).head(3)
    print("Where time piles up (count x mean wait):")
    for _, r in top.iterrows():
        print(f"  {r['from_activity']} -> {r['to_activity']}: {r['count']} cases, "
              f"median wait {r['median_wait_hours']:.1f} h, mean {r['mean_wait_hours']:.1f} h")
    print(f"Slow-merge model: AUC {auc:.2f} on {n_te} newest PRs (trained on {n_tr} older); "
          f"base rate of slow merges in test set {base:.0%}")
    print("Top drivers:", ", ".join(imp["feature"].head(3)))
    print(f"\nFiles written to {out}")


if __name__ == "__main__":
    main()
