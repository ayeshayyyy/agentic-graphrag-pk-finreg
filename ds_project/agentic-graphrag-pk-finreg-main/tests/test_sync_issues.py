from pathlib import Path

import yaml

from scripts.sync_issues import SPEC, build_issues, epic_body, missing, number_from_url


def spec():
    return yaml.safe_load(Path(SPEC).read_text(encoding="utf-8"))


def test_spec_is_consistent():
    data = spec()
    milestones = {item["title"] for item in data["milestones"]}
    issues = build_issues(data)
    titles = [issue["title"] for issue in issues] + list(data["epics"].values())
    assert len(titles) == len(set(titles)), "titles identify issues, so they must be unique"
    for issue in issues:
        assert set(issue["labels"]) <= set(data["labels"])
        assert issue["milestone"] is None or issue["milestone"] in milestones
    assert set(data["epics"]) <= set(data["labels"])


def test_rerun_creates_nothing_new():
    issues = build_issues(spec())
    assert missing(issues, {issue["title"] for issue in issues}) == []


def test_epic_lists_its_tasks_and_ticks_closed_ones():
    issues = [
        {"title": "A", "ws": "w", "state": "closed"},
        {"title": "B", "ws": "w", "state": "open"},
        {"title": "C", "ws": "other", "state": "open"},
    ]
    body = epic_body("w", issues, {"A": 1, "B": 2, "C": 3})
    assert "- [x] #1" in body and "- [ ] #2" in body and "#3" not in body


def test_number_from_url():
    assert number_from_url("https://github.com/a/b/issues/42\n") == 42
