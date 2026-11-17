"""SBP Prudential Regulations / circular structure (issue #7) and the circular -> regulation AMENDS rule."""

from ingest.sbp import parse_sbp_circular, parse_sbp_regulation
from kg.rules import content_words, sbp_booklet, sbp_family, section_of

TOC = """C O N T E N T S
PART-A Definitions 01
PART-B Regulations 06
Regulation R-1 Exposure Limits 06
Regulation R-2 Limit on Exposure Against Contingent Liabilities 07
Regulation R-10 Minimum down payment. 23
Regulation O-1 Undertaking of Cash Payments outside the Bank's 16
Regulation O-2 Window Dressing 16
Regulation O-3 Reconciliation of Inter-branch Accounts 17"""

BODY = """PART - A
D E F I N I T I O N S
1. Bank means a banking company as defined in the Banking Companies Ordinance, 1962.
2. Borrower means a person on whom a bank/DFI has taken any exposure.
PART - B
R E G U L A T I O N S
REGULATION R-1
EXPOSURE LIMITS
1. Single Obligor/Group Limit
Exposure limits for a single obligor would be as under:
31-12-2013 25 25 25 25
2. Related Party Exposure Limit:
REGULATION R-21
LIMIT ON EXPOSURE AGAINST CONTINGENT LIABILITIES OF
BANKS/DFIs
1. Contingent liabilities shall not exceed 10 times of its equity.
REGULATIONS FOR AUTO LOANS/FINANCING
REGULATION R-10
While allowing auto loans, banks shall take a down payment.
ANNEXURE-I
GUIDELINES REGARDING LIMIT ON EXPOSURE"""


def test_regulation_structure():
    units = parse_sbp_regulation("state-x", [(2, TOC), (3, BODY)])
    paths = [u.path for u in units]
    assert ["Definitions", "(2)"] in paths
    assert ["Regulations", "Regulation R-1 Exposure limits", "(1)"] in paths
    assert ["Regulations", "Regulation R-1 Exposure limits", "(2)"] in paths
    # footnote mark glued onto the number ("R-21" after R-1) and a heading wrapped over two lines
    assert ["Regulations", "Regulation R-2 Limit on exposure against contingent liabilities of banks/DFIs",
            "(1)"] in paths
    # no title line in the body: the contents title is used; regulation groups are a path level
    assert ["Regulations", "Auto loans/financing", "Regulation R-10 Minimum down payment"] in paths
    assert ["Annexures", "Annexure I"] in paths
    assert not any("C O N T E N T S" in u.text for u in units)  # contents page skipped
    # a table row starting with a number does not open a paragraph
    r1 = next(u for u in units if u.path[-1] == "(1)" and "Exposure limits" in u.path[1])
    assert "31-12-2013" in r1.text


def test_circular_drops_web_chrome_and_splits_paragraphs():
    page = """State Bank of Pakistan
CIRCULARS
Home - Circulars - BPRD Circular No. 13
REGULATION R-8 OF PRUDENTIAL REGULATIONS
October 07, 2016
Please refer to BPRD Circular No. 06 of 2014.
2. Following amendments in regulation R-8 of Prudential Regulations for Corporate / Commercial Banking.
3. In short term finance facilities, threshold limit of Rs300 million.
2.5 times the equity is not a paragraph."""
    units = parse_sbp_circular("state-c", "BPRD Circular No. 13 of 2016: Regulation R-8", [(1, page)])
    assert [u.path for u in units] == [["BPRD Circular No. 13 of 2016"], ["BPRD Circular No. 13 of 2016", "(2)"],
                                       ["BPRD Circular No. 13 of 2016", "(3)"]]
    assert "CIRCULARS" not in units[0].text and units[0].text.startswith("REGULATION R-8")


def test_aml_and_conduct_framework_styles():
    aml = """Part B
DEFINITIONS
1) "Act" means the Anti-Money Laundering Act 2010.
2) "Bank" shall have the same meaning as under section 5 of the BCO.
Part C
REGULATIONS
REGULATION – 2
CUSTOMER DUE DILIGENCE (CDD)
1) SBP REs shall conduct CDD of their customers.
2) SBP REs shall apply CDD measures as per section 7A (2) of the Act."""
    paths = [u.path for u in parse_sbp_regulation("state-a", [(6, aml)])]
    assert ["Definitions", "(2)"] in paths
    assert ["Regulations", "Regulation 2 Customer due diligence (CDD)", "(2)"] in paths
    ftc = """PART-ll
PILLAR 3: FAIR TREATMENT AND BUSINESS CONDUCT
3.1.2 Customer Mobility
1. FIs shall ensure to provide customers the right to opt-in or opt-out.
2. FIs shall allow customers to exit the contract without penalty.
Pillar 1- Governance and Oversight of this framework shall be referred."""
    paths = [u.path for u in parse_sbp_regulation("state-f", [(24, ftc)])]
    assert ["Part II", "Pillar 3 Fair treatment and business conduct", "3.1.2 Customer Mobility", "(2)"] in paths
    assert not any("Pillar 1" in p for path in paths for p in path)  # a sentence, not a heading


def test_kg_helpers_for_sbp():
    assert section_of(["Regulations", "Regulation 2 Customer due diligence (CDD)", "(1)"])[1] == "2"
    assert sbp_booklet({"regulator": "SBP", "doc_type": "regulation",
                        "title": "Prudential Regulations for Small & Medium Enterprise Financing"}) == "sme"
    assert sbp_booklet({"regulator": "SBP", "doc_type": "regulation",
                        "title": "Business Conduct & Fair Treatment of Consumers (FTC) Regulatory Framework"}) == ""
    assert section_of(["Regulations", "Regulation R-8 Classification and provisioning", "(3)"]) == (
        ["Regulations", "Regulation R-8 Classification and provisioning"], "R-8")
    assert sbp_family("R-8 of Prudential Regulations for Corporate / Commercial Banking") == "corporate"
    assert sbp_family("R-22 for Consumer Financing") == "consumer"
    assert sbp_family("R-11 for Small and Medium Enterprises Financing") == "sme"
    assert "resched" in content_words("Rescheduling of loans") and "shall" not in content_words("shall")
