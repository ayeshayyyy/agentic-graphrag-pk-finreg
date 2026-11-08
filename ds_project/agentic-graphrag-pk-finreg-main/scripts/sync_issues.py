"""Create the GitHub backlog from .github/issues.yml. Safe to rerun: nothing is duplicated.

Requires an authenticated GitHub CLI. Usage:
    python scripts/sync_issues.py --repo OWNER/NAME [--dry-run] [--project "Board title"]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

SPEC = Path(__file__).parent.parent / ".github" / "issues.yml"


def build_issues(spec: dict) -> list[dict]:
    """Turn the spec into plain issue records: tasks, then fixes, then epics."""
    issues = []
    for task in spec["tasks"]:
        labels = [task["ws"], "type:task"] + (["priority:high"] if task.get("priority") else [])
        body = f"**Done when:** {task['done']}\n"
        if task.get("needs"):
            body += f"\n**Needs:** {task['needs']}\n"
        issues.append(
            {
                "title": task["title"],
                "body": body + "\nSee `PROJECT_PLAN.md`.\n",
                "labels": labels,
                "milestone": task["milestone"],
                "state": task.get("state", "open"),
                "ws": task["ws"],
            }
        )
    for fix in spec["fixes"]:
        issues.append(
            {
                "title": f"Proposal fix: {fix['title']}",
                "body": "See `PROJECT_PLAN.md`, section 1.\n",
                "labels": [fix["ws"], "type:decision"],
                "milestone": None,
                "state": "open",
                "ws": fix["ws"],
            }
        )
    return issues


def missing(issues: list[dict], existing_titles: set[str]) -> list[dict]:
    return [issue for issue in issues if issue["title"] not in existing_titles]


def epic_body(ws: str, issues: list[dict], numbers: dict[str, int]) -> str:
    lines = []
    for issue in issues:
        if issue["ws"] == ws and issue["title"] in numbers:
            mark = "x" if issue["state"] == "closed" else " "
            lines.append(f"- [{mark}] #{numbers[issue['title']]}")
    return "Tracks this workstream. See `PROJECT_PLAN.md`.\n\n" + "\n".join(lines) + "\n"


def gh(*args: str, dry_run: bool = False) -> str:
    if dry_run:
        print("  gh", " ".join(args)[:110])
        return ""
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def list_issues(repo: str) -> dict[str, int]:
    output = gh(
        "issue", "list", "-R", repo, "--state", "all", "--limit", "1000",
        "--json", "title,number",
    )  # fmt: skip
    return {item["title"]: item["number"] for item in json.loads(output or "[]")}


def number_from_url(url: str) -> int:
    return int(url.strip().rsplit("/", 1)[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--project", help="also add every issue to this project board")
    args = parser.parse_args()
    dry = args.dry_run
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))

    for name, label in spec["labels"].items():
        gh(
            "label", "create", name, "-R", args.repo, "--force",
            "--color", label["color"], "--description", label["description"],
            dry_run=dry,
        )  # fmt: skip

    existing_milestones = set()
    if not dry:
        output = gh("api", f"repos/{args.repo}/milestones?state=all&per_page=100")
        existing_milestones = {item["title"] for item in json.loads(output)}
    for milestone in spec["milestones"]:
        if milestone["title"] not in existing_milestones:
            gh(
                "api", f"repos/{args.repo}/milestones", "-f", f"title={milestone['title']}",
                "-f", f"description={milestone['description']}",
                dry_run=dry,
            )  # fmt: skip

    numbers = {} if dry else list_issues(args.repo)
    issues = build_issues(spec)
    new_issues = missing(issues, set(numbers))
    print(f"{len(issues)} issues in spec, {len(new_issues)} to create")
    for issue in new_issues:
        command = ["issue", "create", "-R", args.repo, "--title", issue["title"]]
        command += ["--body", issue["body"]]
        for label in issue["labels"]:
            command += ["--label", label]
        if issue["milestone"]:
            command += ["--milestone", issue["milestone"]]
        url = gh(*command, dry_run=dry)
        if not dry:
            numbers[issue["title"]] = number_from_url(url)
            if issue["state"] == "closed":
                gh("issue", "close", "-R", args.repo, str(numbers[issue["title"]]))

    for ws, title in spec["epics"].items():
        body = epic_body(ws, issues, numbers)
        if title in numbers:
            gh("issue", "edit", "-R", args.repo, str(numbers[title]), "--body", body, dry_run=dry)
        else:
            url = gh(
                "issue", "create", "-R", args.repo, "--title", title, "--body", body,
                "--label", ws, "--label", "type:epic",
                dry_run=dry,
            )  # fmt: skip
            if not dry:
                numbers[title] = number_from_url(url)

    if args.project and not dry:
        owner = args.repo.split("/")[0]
        projects = json.loads(gh("project", "list", "--owner", owner, "--format", "json"))
        match = [p for p in projects["projects"] if p["title"] == args.project]
        if match:
            project = match[0]
        else:
            project = json.loads(
                gh("project", "create", "--owner", owner, "--title", args.project,
                   "--format", "json")
            )  # fmt: skip
        for number in numbers.values():
            url = f"https://github.com/{args.repo}/issues/{number}"
            gh("project", "item-add", str(project["number"]), "--owner", owner, "--url", url)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
