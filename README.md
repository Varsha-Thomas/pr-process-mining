# Where do pull requests wait? Process mining on pandas-dev/pandas

**Live dashboard:** https://pr-process-mining.vercel.app

Most pandas pull requests merge within a day, but about one in five takes longer than a week. This project treats each pull request as a case in a process, mines the event log, and finds that the time to the first reply is the strongest predictor of a slow merge.

![Process flow](docs/process_flow.png)

## Key results

| Metric | Value |
| --- | --- |
| Pull requests analysed | 6,803 human-authored (opened since 1 Jan 2025), 25,063 events, bots removed |
| Process variants | 540; the most common covers 14% of cases |
| Merged PRs | 4,457; median time to merge 1.05 days |
| Slow merges (over 7 days) | 22% of merged PRs |
| Median first response | 22.4 hours; 47% of PRs never get a response |
| Rework (changes requested) | 12% |
| Slow-merge model | AUC 0.84 on the newest 892 PRs (trained on 3,565 older ones) |

PRs answered within 24 hours were slow-merged about 10% of the time, versus about 49% for later replies. This is an association, not proof of cause.

## What is in here

| File | Purpose |
| --- | --- |
| `pull_pr_events.py` | Pulls PRs and their timeline events from the GitHub GraphQL API into `data/events.csv` and `data/cases.csv` |
| `analyze_process.py` | Cleans the event log, builds case metrics, discovers the directly-follows graph with PM4Py, trains the slow-merge model, writes CSVs for Power BI to `data/powerbi/` |
| `pr_process_mining.pbix` | Power BI report (star schema, DAX measures, 8 pages) |
| `corporate_theme.json` | Power BI theme used by the report |
| `pbi_process_flow.py` | Draws the process-flow graph image used on the report's flow page |
| `site/` | The interactive web dashboard (single `index.html`, deployed on Vercel) |

## How to run it

```bash
pip install -r requirements.txt

# 1. Get a GitHub personal access token (classic, no scopes needed) and set it
export GITHUB_TOKEN=...            # PowerShell: $env:GITHUB_TOKEN="..."

# 2. Pull the data (about 7,000 PRs)
python pull_pr_events.py --repo pandas-dev/pandas --since 2025-01-01 --max-prs 8000

# 3. Mine and model
python analyze_process.py
```

The outputs land in `data/powerbi/`. Open `pr_process_mining.pbix` and point its data sources at that folder.

## Method

1. **Event log.** Each PR is a case. Events: opened, review requested, ready for review, reviewed (commented, changes requested, approved), merged, closed, reopened.
2. **Cleaning.** Bot-authored PRs and bot actions are removed. A duplicate "Closed" within 10 seconds of a merge is dropped.
3. **Discovery.** PM4Py builds the directly-follows graph with frequency and median/mean waiting times, plus variants.
4. **Model.** A gradient-boosted classifier predicts whether a merge takes over 7 days. It uses only information known at first response, so review rounds are excluded to avoid leakage. The split is by time, not random. Permutation importance ranks the drivers: first-response time, whether the first response was an approval, and PR size.

## Limits

- Open PRs are excluded from the slow-merge target, so recent PRs lean towards fast merges.
- The "over 7 days" first-response band is slow almost by definition.
- The what-if comparison is descriptive, not causal.
- Pull request latency and first-response time have been studied before; this project applies the approach to a recent snapshot of pandas and is not a new finding.

## Data and licences

Data comes from the public GitHub API for the pandas-dev/pandas repository. PM4Py is licensed AGPL v3; check its terms before reusing this code commercially.
