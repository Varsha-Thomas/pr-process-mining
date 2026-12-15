"""
Pull pull-request history from GitHub (GraphQL API) and build a process-mining
event log plus a case table.

Setup:
    pip install requests pandas
    set GITHUB_TOKEN=<your personal access token>      (Windows cmd)
    $env:GITHUB_TOKEN="<your token>"                   (PowerShell)

Run:
    python pull_pr_events.py --repo pandas-dev/pandas --since 2024-01-01

Outputs (in ./data):
    events.csv  one row per event: case_id, activity, timestamp, actor, actor_is_bot
    cases.csv   one row per PR:    case_id, created_at, closed_at, merged_at, state,
                                   additions, deletions, changed_files, author, author_is_bot
Never commit your token. Keep it in an environment variable only.
"""
import argparse
import os
import sys
import time

import pandas as pd
import requests

API = "https://api.github.com/graphql"

QUERY = """
query($owner: String!, $name: String!, $after: String) {
  rateLimit { remaining resetAt }
  repository(owner: $owner, name: $name) {
    pullRequests(first: 25, after: $after,
                 orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        createdAt
        closedAt
        mergedAt
        state
        additions
        deletions
        changedFiles
        author { login __typename }
        timelineItems(first: 100, itemTypes: [
          REVIEW_REQUESTED_EVENT, READY_FOR_REVIEW_EVENT, PULL_REQUEST_REVIEW,
          MERGED_EVENT, CLOSED_EVENT, REOPENED_EVENT
        ]) {
          nodes {
            __typename
            ... on ReviewRequestedEvent { createdAt actor { login __typename } }
            ... on ReadyForReviewEvent  { createdAt actor { login __typename } }
            ... on PullRequestReview    { submittedAt state author { login __typename } }
            ... on MergedEvent          { createdAt actor { login __typename } }
            ... on ClosedEvent          { createdAt actor { login __typename } }
            ... on ReopenedEvent        { createdAt actor { login __typename } }
          }
        }
      }
    }
  }
}
"""

REVIEW_ACTIVITY = {
    "APPROVED": "Review: approved",
    "CHANGES_REQUESTED": "Review: changes requested",
    "COMMENTED": "Review: commented",
    "DISMISSED": "Review: dismissed",
}


def post(session, variables, retries=5):
    for attempt in range(retries):
        try:
            r = session.post(API, json={"query": QUERY, "variables": variables}, timeout=60)
            if r.status_code in (502, 503, 504):
                raise requests.RequestException(f"server {r.status_code}")
            r.raise_for_status()
            data = r.json()
            if "errors" in data:
                raise RuntimeError(data["errors"])
            return data["data"]
        except (requests.RequestException, RuntimeError) as exc:
            wait = 2 ** attempt * 3
            print(f"  request failed ({exc}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise SystemExit("Giving up after repeated errors.")


def actor_fields(actor):
    if not actor:
        return None, False
    return actor.get("login"), actor.get("__typename") == "Bot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="pandas-dev/pandas")
    ap.add_argument("--since", default="2024-01-01", help="oldest PR creation date, YYYY-MM-DD")
    ap.add_argument("--max-prs", type=int, default=6000)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise SystemExit("Set the GITHUB_TOKEN environment variable first.")

    owner, name = args.repo.split("/")
    since = pd.Timestamp(args.since, tz="UTC")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}"})

    cases, events = [], []
    after, done = None, False

    while not done:
        data = post(session, {"owner": owner, "name": name, "after": after})
        rl = data["rateLimit"]
        page = data["repository"]["pullRequests"]

        for pr in page["nodes"]:
            created = pd.Timestamp(pr["createdAt"])
            if created < since or len(cases) >= args.max_prs:
                done = True
                break

            cid = pr["number"]
            author, author_bot = actor_fields(pr["author"])
            cases.append({
                "case_id": cid, "created_at": pr["createdAt"], "closed_at": pr["closedAt"],
                "merged_at": pr["mergedAt"], "state": pr["state"],
                "additions": pr["additions"], "deletions": pr["deletions"],
                "changed_files": pr["changedFiles"], "author": author,
                "author_is_bot": author_bot,
            })
            events.append({"case_id": cid, "activity": "PR opened",
                           "timestamp": pr["createdAt"], "actor": author,
                           "actor_is_bot": author_bot})

            for n in pr["timelineItems"]["nodes"]:
                t = n["__typename"]
                if t == "PullRequestReview":
                    if not n.get("submittedAt"):
                        continue
                    activity = REVIEW_ACTIVITY.get(n["state"], "Review: other")
                    ts, who = n["submittedAt"], n.get("author")
                else:
                    activity = {
                        "ReviewRequestedEvent": "Review requested",
                        "ReadyForReviewEvent": "Marked ready for review",
                        "MergedEvent": "Merged",
                        "ClosedEvent": "Closed",
                        "ReopenedEvent": "Reopened",
                    }[t]
                    ts, who = n["createdAt"], n.get("actor")
                login, is_bot = actor_fields(who)
                events.append({"case_id": cid, "activity": activity, "timestamp": ts,
                               "actor": login, "actor_is_bot": is_bot})

        print(f"{len(cases)} PRs fetched; API budget left: {rl['remaining']}")
        if not page["pageInfo"]["hasNextPage"]:
            break
        after = page["pageInfo"]["endCursor"]
        if rl["remaining"] < 50:
            reset = pd.Timestamp(rl["resetAt"])
            pause = max((reset - pd.Timestamp.now(tz="UTC")).total_seconds(), 0) + 5
            print(f"Near rate limit; sleeping {pause:.0f}s")
            time.sleep(pause)

    os.makedirs(args.out, exist_ok=True)
    ev = pd.DataFrame(events)
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], utc=True)
    ev = ev.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    ca = pd.DataFrame(cases)

    ev.to_csv(os.path.join(args.out, "events.csv"), index=False)
    ca.to_csv(os.path.join(args.out, "cases.csv"), index=False)
    print(f"Saved {len(ca)} cases and {len(ev)} events to {args.out}/")

    # PRs with 100+ timeline items would be truncated by this query; flag them.
    big = ev.groupby("case_id").size()
    print(f"Cases near the 100-item timeline cap: {(big >= 100).sum()}")


if __name__ == "__main__":
    main()
