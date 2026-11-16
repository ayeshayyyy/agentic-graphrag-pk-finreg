"""Structure parsing, bank table parsing and parent/child chunking (issues #15-#17)."""

from contracts.models import Chunk
from ingest.bank_tables import BankTableParser
from ingest.chunk import CHILD_MAX, PARENT_MAX, build_chunks
from ingest.structure import is_toc_page, match_section, parse_statute
from ingest.tokens import count_tokens

ORDINANCE_P1 = """Chapter III - Tax on Taxable Income
PART I
HEADS OF INCOME
9. Taxable income.-The taxable income of a person for a tax year shall be
the total income of the person.
12. Salary.- (1) Any salary received by an employee in a tax year shall be
chargeable to tax.
(2) Salary means any amount received by an employee, including-
(a) any pay, wages or other remuneration;
(b) any perquisite;
1 Words inserted by the Finance Act, 2025.
2 Clause (c) omitted by the Finance Act, 2020."""

ORDINANCE_P2 = """Chapter III - Tax on Taxable Income
(3) Where an employee receives a non-resident allowance, it is salary.
3[12A. Tax on non-resident persons.- (1) A tax shall be imposed."""


def test_match_section_requires_terminator():
    assert match_section("149. Salary.-(1) Every employer paying salary") == ("149", "Salary")
    assert match_section("6. Tax on certain payments to non-residents.- (1) Subject")[1] == (
        "Tax on certain payments to non-residents"
    )
    assert match_section("1. Investor's Name(s)") is None
    assert match_section("7B. Tax on profit on debt", "of a person.- (1) text")[0] == "7B"
    assert match_section("1[7B. Tax on profit on debt.-(1) Subject")[0] == "7B"


def test_statute_hierarchy_pages_and_footnotes():
    units = parse_statute("d", "Ord", [(5, ORDINANCE_P1), (6, ORDINANCE_P2)], footnotes=True)
    by_path = {u.section: u for u in units}
    s12_1 = by_path["chapter:III Tax on Taxable Income > part:I > s.12 Salary > (1)"]
    assert "chargeable to tax" in s12_1.text and s12_1.pages == [5]
    # sub-section (3) continues on the next page under the same section
    s12_3 = by_path["chapter:III Tax on Taxable Income > part:I > s.12 Salary > (3)"]
    assert s12_3.pages == [6]
    assert any(u.kind == "footnote" and "Finance Act, 2025" in u.text for u in units)
    assert not any("Finance Act, 2025" in u.text for u in units if u.kind != "footnote")
    assert any(u.section.endswith("s.12A Tax on non-resident persons > (1)") for u in units)
    # the running chapter header doesn't create a duplicate container
    assert all(u.path[0].startswith("chapter:III") for u in units)


def test_toc_page_detection():
    toc = "\n".join(f"{i}. Section title number {i} {i * 3}" for i in range(1, 12))
    assert is_toc_page(toc)
    assert not is_toc_page(ORDINANCE_P1)


def test_bank_rows_keep_hierarchy_and_headers_across_pages():
    p = BankTableParser("b", "HBL", "2026-H2")
    p.feed_table(3, 0, [
        ["Description", None, None, "Charges", "FED/ST\nApplicable"],
        ["INTERNATIONAL BANKING", None, None, None, ""],
        ["Part A", None, "IMPORTS", None, ""],
        ["4", "", "L/C Amendment Charges", "", ""],
        [None, "a", "Amendment for increase", "Rs. 1,400/- Flat", "YES"],
    ])
    # table continues on the next page, the header row repeats
    p.feed_table(4, 0, [
        ["Description", None, None, "Charges", "FED/ST\nApplicable"],
        [None, "b", "Amendment other", "Rs. 1,000/- Flat", "NO"],
    ])
    rows = [u for u in p.units if u.kind == "bank_row"]
    assert rows[0].path == ["INTERNATIONAL BANKING", "Part A: IMPORTS", "4 L/C Amendment Charges"]
    assert "Charges: Rs. 1,400/- Flat" in rows[0].text and "FED/ST applicable: YES" in rows[0].text
    assert rows[1].path == rows[0].path and rows[1].pages == [4]
    m = p.metrics
    assert [x.value for x in m] == ["Rs. 1,400/- Flat", "Rs. 1,000/- Flat"]
    assert m[0].unit == "PKR" and m[0].metric == "Charges" and m[0].page == 3
    assert m[0].entity == "HBL | INTERNATIONAL BANKING > Part A: IMPORTS > 4 L/C Amendment Charges > a Amendment for increase"


def test_bank_two_row_header_and_ranges():
    p = BankTableParser("m", "Meezan Bank", "2026-H1")
    p.feed_table(4, 0, [
        ["Amount Range", None, "1st Quarter or part thereof", "Subsequent quarters"],
        ["From", "To", None, None],
        ["500,001", "800,000", "3,250", "1,625"],
    ])
    vals = {(x.metric, x.value) for x in p.metrics}
    assert ("1st Quarter or part thereof", "3,250") in vals
    assert ("Amount Range From", "500,001") in vals
    assert ("To", "800,000") in vals


def test_chunks_respect_budgets_and_contract():
    long_sub = "\n".join(f"({chr(97 + i % 26)}) " + "the taxpayer shall furnish the return " * 12
                         for i in range(40))
    text = "12. Salary.- (1) Salary is taxable.\n(2) Salary includes-\n" + long_sub
    units = parse_statute("d", "Ord", [(1, text)], footnotes=False)
    chunks, u2c = build_chunks(units, {"d": "Income Tax Ordinance"})
    parents = [c for c in chunks if c.parent_id is None]
    children = [c for c in chunks if c.parent_id]
    assert parents and children
    assert all(c.token_count <= CHILD_MAX for c in children)
    assert all(c.token_count <= PARENT_MAX for c in parents)
    assert all(c.text.startswith("Income Tax Ordinance | ") for c in chunks)
    assert all(Chunk.model_validate(c.model_dump()) for c in chunks)
    assert {c.parent_id for c in children} <= {p.chunk_id for p in parents}
    assert set(u2c) == {u.unit_id for u in units}
    assert all(c.token_count == count_tokens(c.text) for c in chunks)
