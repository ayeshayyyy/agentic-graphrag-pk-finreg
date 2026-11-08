from pathlib import Path

import pytest
import requests

from contracts import Candidate
from ingest.collector import Manifest, VerificationError, collect, store_document, verify_pdf
from ingest.scrape import verify_all
from ingest.scrapers.base import AccessBlocked, Adapter, PoliteClient
from ingest.scrapers.manual_import import import_inbox
from ingest.scrapers.sources import FbrAdapter, HblAdapter, MeezanAdapter, amended_date, half_year

FIXTURES = Path(__file__).parent / "fixtures"
PDF = b"%PDF-1.7\n" + b"x" * 4096 + b"\n%%EOF\n"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def make_response(status=200, body=b"", headers=None):
    response = requests.Response()
    response.status_code = status
    response._content = body
    response.headers.update(headers or {})
    return response


class FakeSession:
    """Serves canned responses by URL and records every request."""

    def __init__(self, routes):
        self.routes = routes
        self.headers = {}
        self.calls = []

    def get(self, url, **_):
        self.calls.append(url)
        result = self.routes.get(url, make_response(404))
        return result.pop(0) if isinstance(result, list) else result


def make_client(routes, **kwargs):
    session = FakeSession(routes)
    client = PoliteClient(session=session, sleep=lambda _: None, **kwargs)
    return client, session


ROBOTS_OPEN = make_response(200, b"User-agent: *\nAllow: /\n")


def test_robots_disallow_is_obeyed():
    robots = make_response(200, b"User-agent: *\nDisallow: /private/\n")
    client, session = make_client({"https://a.pk/robots.txt": robots})
    with pytest.raises(AccessBlocked):
        client.get("https://a.pk/private/x.pdf")
    assert session.calls == ["https://a.pk/robots.txt"]


def test_refused_robots_file_stops_everything():
    client, session = make_client({"https://a.pk/robots.txt": make_response(403)})
    with pytest.raises(AccessBlocked):
        client.get("https://a.pk/page")
    assert session.calls == ["https://a.pk/robots.txt"]


@pytest.mark.parametrize("status", [401, 403, 429, 451])
def test_refusal_is_never_retried(status):
    client, session = make_client(
        {"https://a.pk/robots.txt": ROBOTS_OPEN, "https://a.pk/p": make_response(status)}
    )
    with pytest.raises(AccessBlocked):
        client.get("https://a.pk/p")
    assert session.calls.count("https://a.pk/p") == 1


def test_cloudflare_challenge_counts_as_refusal():
    challenge = make_response(200, b"ok", {"cf-mitigated": "challenge"})
    client, _ = make_client({"https://a.pk/robots.txt": ROBOTS_OPEN, "https://a.pk/p": challenge})
    with pytest.raises(AccessBlocked):
        client.get("https://a.pk/p")


def test_server_errors_are_retried():
    routes = {
        "https://a.pk/robots.txt": ROBOTS_OPEN,
        "https://a.pk/p": [make_response(503), make_response(200, b"fine")],
    }
    client, _ = make_client(routes)
    assert client.get("https://a.pk/p").content == b"fine"


def test_rate_limit_waits_between_requests():
    waits = []
    session = FakeSession({"https://a.pk/robots.txt": ROBOTS_OPEN})
    session.routes["https://a.pk/p"] = make_response(200, b"x")
    client = PoliteClient(session=session, sleep=waits.append, clock=lambda: 100.0, min_delay=3)
    client.get("https://a.pk/p")
    assert waits == [3]


def test_user_agent_is_honest_and_has_no_email():
    client, session = make_client({})
    agent = session.headers["User-Agent"]
    assert agent == client.user_agent
    assert "agentic-graphrag" in agent and "Mozilla" not in agent and "@" not in agent


@pytest.mark.parametrize(
    "data",
    [
        b"<html>The Requested Page does not Exist</html>" * 100,
        b"%PDF-1.7 tiny",
        b"%PDF-1.7\n" + b"x" * 8000,
    ],
    ids=["soft-404", "too-small", "truncated"],
)
def test_bad_files_are_rejected(data):
    with pytest.raises(VerificationError):
        verify_pdf(data)


def test_fbr_takes_only_the_current_ordinance_and_rules():
    adapter = FbrAdapter()
    (ordinance,) = adapter.parse_ordinance(fixture("fbr_ordinance.html"))
    assert ordinance.title == "Income Tax Ordinance, 2001 Amended upto 30.06.2026"
    assert ordinance.version_date == "2026-06-30"
    (rules,) = adapter.parse_rules(fixture("fbr_rules.html"))
    assert rules.version_date == "2026-09-15"


def test_fbr_finance_acts_respect_min_year():
    acts = list(FbrAdapter(min_year=2024).parse_finance_acts(fixture("fbr_finance.html")))
    assert [act.title for act in acts] == ["Finance Act 2026", "Finance Act 2025", "Finance Act 2024"]


def test_hbl_keeps_english_schedules_only():
    docs = list(HblAdapter().parse(fixture("hbl_sobc.html")))
    assert docs
    assert all(doc.publisher == "HBL" and "urdu" not in doc.source_url.lower() for doc in docs)
    assert all(doc.source_url.startswith("https://www.hbl.com/assets/") for doc in docs)
    assert all(int(doc.version_date[:4]) >= 2025 for doc in docs)
    assert "Gender" not in " ".join(doc.title for doc in docs)


def test_meezan_matches_english_schedules_only():
    docs = list(MeezanAdapter().parse(fixture("meezan_home.html")))
    assert {doc.version_date for doc in docs} == {"2025-H1", "2025-H2", "2026-H1", "2026-H2"}
    assert all("SOC-ENG" in doc.source_url for doc in docs)


def test_date_helpers():
    assert amended_date("Amended upto 30.06.2026") == "2026-06-30"
    assert amended_date("Amended upto 8th September, 2020") == ""
    assert half_year("SOBC for July to December 2026") == "2026-H2"
    assert half_year("SOBC January to June 2026") == "2026-H1"


def candidate(url="https://a.pk/doc.pdf"):
    return Candidate(
        regulator="FBR",
        publisher="Federal Board of Revenue",
        title="Doc",
        source_url=url,
        listing_url="https://a.pk/",
        doc_type="ordinance",
    )


class OneDoc(Adapter):
    name = "one"

    def __init__(self, *urls):
        self.urls = urls or ("https://a.pk/doc.pdf",)

    def discover(self, client):
        for url in self.urls:
            yield candidate(url)


def test_collect_stores_records_and_reruns_cleanly(tmp_path):
    routes = {"https://a.pk/robots.txt": ROBOTS_OPEN, "https://a.pk/doc.pdf": make_response(200)}
    routes["https://a.pk/doc.pdf"]._content = PDF
    routes["https://a.pk/doc.pdf"].raw = None
    routes["https://a.pk/doc.pdf"]._content_consumed = True
    client, session = make_client(routes)
    manifest = Manifest(tmp_path / "manifest.csv")

    report = collect(OneDoc(), client, manifest, tmp_path, log=lambda _: None)
    assert len(report.added) == 1
    assert verify_all(Manifest(tmp_path / "manifest.csv"), tmp_path) == 0

    before = session.calls.count("https://a.pk/doc.pdf")
    rerun = collect(OneDoc(), client, Manifest(tmp_path / "manifest.csv"), tmp_path, log=print)
    assert rerun.skipped == 1 and not rerun.added
    assert session.calls.count("https://a.pk/doc.pdf") == before


def test_dry_run_downloads_nothing(tmp_path):
    client, session = make_client({"https://a.pk/robots.txt": ROBOTS_OPEN})
    manifest = Manifest(tmp_path / "manifest.csv")
    report = collect(OneDoc(), client, manifest, tmp_path, dry_run=True, log=lambda _: None)
    assert report.found == 1 and not manifest.rows and not session.calls


def test_refusal_stops_the_run(tmp_path):
    routes = {"https://a.pk/robots.txt": ROBOTS_OPEN, "https://a.pk/1.pdf": make_response(403)}
    client, session = make_client(routes)
    adapter = OneDoc("https://a.pk/1.pdf", "https://a.pk/2.pdf")
    manifest = Manifest(tmp_path / "manifest.csv")
    report = collect(adapter, client, manifest, tmp_path, log=lambda _: None)
    assert report.blocked and "https://a.pk/2.pdf" not in session.calls


def test_duplicate_content_from_another_host_is_dropped(tmp_path):
    manifest = Manifest(tmp_path / "manifest.csv")
    first = store_document(PDF, candidate(), manifest, tmp_path, "scraped", "")
    second = store_document(PDF, candidate("https://b.pk/x.pdf"), manifest, tmp_path, "scraped", "")
    assert first is not None and second is None and len(manifest.rows) == 1


def test_verify_all_catches_a_changed_file(tmp_path):
    manifest = Manifest(tmp_path / "manifest.csv")
    doc = store_document(PDF, candidate(), manifest, tmp_path, "scraped", "")
    (tmp_path / doc.path).write_bytes(PDF + b"changed")
    assert verify_all(manifest, tmp_path) == 1


def test_manual_import_keeps_provenance(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "pr.pdf").write_bytes(PDF)
    (inbox / "fake.pdf").write_bytes(b"<html>" * 1000)
    (inbox / "inbox.csv").write_text(
        "filename,regulator,publisher,title,source_url,listing_url,doc_type,version_date,licence_note\n"
        "pr.pdf,SBP,State Bank of Pakistan,PR SME,https://sbp.example/pr.pdf,,regulation,,\n"
        "fake.pdf,SBP,State Bank of Pakistan,Fake,https://sbp.example/f.pdf,,regulation,,\n"
        "pr.pdf,SBP,State Bank of Pakistan,No source,,,regulation,,\n",
        encoding="utf-8",
    )
    manifest = Manifest(tmp_path / "raw" / "manifest.csv")
    added, problems = import_inbox(inbox, manifest, tmp_path / "raw", log=lambda _: None)
    assert (added, problems) == (1, 2)
    assert manifest.rows[0].acquired_via == "manual"
    assert manifest.rows[0].source_url == "https://sbp.example/pr.pdf"
