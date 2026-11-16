"""Write the seed slice (issue #19): data/seed/qa_seed.jsonl, validated against QAItem.

Items were written by reading the source documents (not the KG). They are split="seed": a CI fixture
and smoke set, never part of dev/test. Evidence spans carry a short quote + doc_id + page so they
survive re-parsing (chunk ids can change).

    python scripts/make_seed.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from contracts.models import QAItem

HBL26H2 = "hbl-614f617c3c2f"
HBL26H1 = "hbl-5109930f9e0b"
ITO = "federal-1b611d31c667"
FA24 = "federal-6b12faf0b1e9"
FA25 = "federal-a17a0c7d2082"
FA26 = "federal-49ad283594c4"
MEEZAN = "meezan-49f6a83ddc2d"


def span(doc, page, quote):
    return {"doc_id": doc, "page": page, "quote": quote}


ITEMS = [
    # --- bank fee lookups (1 hop: product -> metric) ---
    ("seed-001", "What does HBL charge for an L/C amendment under its July to December 2026 schedule of charges?",
     "Rs. 1,400/- flat per transaction (or commission under item 1 if the amendment increases the amount or extends the shipment period).",
     ["Rs. 1,400"], [span(HBL26H2, 4, "Rs. 1,400/- Flat per transaction or commission under item (1) above")],
     "fee_lookup", 1),
    ("seed-002", "How much is HBL's charge for issuing a banker's cheque through an account (July-December 2026)?",
     "Rs. 750/- flat.", ["Rs. 750"], [span(HBL26H2, 9, "Rs. 750/- Flat")], "fee_lookup", 1),
    ("seed-003", "What is HBL's cheque book issuance charge in the July to December 2026 SOBC?",
     "Rs. 40/- flat per leaf, recovered when the cheque book is issued.", ["Rs. 40", "per leaf"],
     [span(HBL26H2, 20, "Rs. 40/- Flat per leaf to be recovered at the time of issuance of Cheque Book")],
     "fee_lookup", 1),
    ("seed-004", "Which HBL accounts are exempt from cheque book issuance charges in the July-December 2026 schedule?",
     "HBL Freedom Account, HBL Haryali Account and HBL Conventional Current Account holders maintaining a monthly average balance of PKR 40,000 or above, and Branchless Banking account holders.",
     ["Freedom Account", "40,000", "Branchless Banking"],
     [span(HBL26H2, 20, "HBL Freedom Account, HBL Haryali Account, and HBL Conventional Current Account on maintaining PKR 40,000 or above monthly average balance")],
     "exception", 2),
    ("seed-005", "What does HBL charge for an inter bank funds transfer (IBFT) through a branch above Rs. 25,000 in July-December 2026?",
     "Up to 0.1% or Rs. 200 (inclusive of FED/ST); transfers from Rs. 1 to 25,000 are free.",
     ["0.1%", "Rs. 200"], [span(HBL26H2, 10, "Up to 0.1% or Rs. 200 (inclusive of FED/ST)")], "fee_lookup", 1),
    ("seed-006", "What is the annual fee for a primary PayPak Chip HBL debit card in the July-December 2026 schedule?",
     "Rs. 2,000/-.", ["Rs. 2,000"], [span(HBL26H2, 22, "PayPak Chip - Rs. 2,000/-")], "fee_lookup", 1),
    ("seed-007", "What is the annual fee of the HBL Green credit card for July to December 2026?",
     "Rs. 6,500/-.", ["Rs. 6,500"], [span(HBL26H2, 17, "Rs. 6,500/- for HBL Green Card")], "fee_lookup", 1),
    ("seed-008", "How much does HBL charge to deliver a cheque book by registered mail or courier (July-December 2026)?",
     "Rs. 185/- flat.", ["Rs. 185"], [span(HBL26H2, 20, "Rs. 185/- Flat")], "fee_lookup", 1),
    ("seed-009", "What is HBL's charge for courier delivery of a banker's cheque in the July-December 2026 SOBC?",
     "Rs. 250/-.", ["Rs. 250"], [span(HBL26H2, 9, "Rs. 250/-")], "fee_lookup", 1),
    ("seed-010", "Did HBL change its L/C amendment charge between the January-June 2026 and July-December 2026 schedules?",
     "No. Both schedules set it at Rs. 1,400/- flat per transaction.",
     ["Rs. 1,400"],
     [span(HBL26H1, 2, "Rs. 1,400/- Flat per transaction"), span(HBL26H2, 4, "Rs. 1,400/- Flat per transaction")],
     "temporal_comparison", 2),
    ("seed-011", "What is Meezan Bank's import letter of credit commission for the first quarter on an amount up to Rs. 500,000 (January-June 2026)?",
     "Rs. 2,500 for the first quarter (and Rs. 1,250 for each subsequent quarter).", ["2,500"],
     [span(MEEZAN, 4, "500,000 2,500 1,250")], "fee_lookup", 1),
    # --- statute lookups ---
    ("seed-012", "Under section 149 of the Income Tax Ordinance, at what rate must an employer deduct tax from salary?",
     "At the employee's average rate of tax, computed at the rates in Division I of Part I of the First Schedule on the employee's estimated salary income for the tax year.",
     ["average rate of tax", "Division I of Part I of the First Schedule"],
     [span(ITO, 333, "deduct tax from the amount paid at the employee's average rate of tax")], "provision_lookup", 1),
    ("seed-013", "How does the Income Tax Ordinance 2001 define a non-resident person?",
     "A non-resident person means a non-resident person as defined in section 81.", ["section 81"],
     [span(ITO, 40, "\"non-resident person\" means a non-resident person as defined in Section 81")], "definition", 1),
    ("seed-014", "From which tax year does the super tax on high earning persons under section 4C apply, and at what rates?",
     "From tax year 2022 onwards, at the rates in Division IIB of Part I of the First Schedule.",
     ["2022", "Division IIB"],
     [span(ITO, 54, "A super tax shall be imposed for tax year 2022 and onwards at the rates specified in Division IIB of Part I of the First Schedule")],
     "provision_lookup", 1),
    ("seed-015", "Did section 4C super tax apply to banking companies for tax year 2022?",
     "No. The proviso says section 4C does not apply to a banking company for tax year 2022.",
     ["banking company", "2022"], [span(ITO, 54, "this section shall not apply to a banking company for tax year 2022")],
     "exception", 1),
    # --- amendments (multi-hop: Finance Act -> provision) ---
    ("seed-016", "What did the Finance Act 2025 add to section 149 of the Income Tax Ordinance?",
     "It inserted sub-section (1A) after sub-section (1): a person paying pension to a former employee below seventy years of age whose pension exceeds rupees ten million in a tax year must deduct tax at the time of payment.",
     ["(1A)", "seventy", "ten million"],
     [span(FA25, 72, "in section 149, after sub-section (1), the following new sub-section shall be inserted")],
     "amendment", 2),
    ("seed-017", "Which change did the Finance Act 2024 make to sub-section (1) of section 149?",
     "It inserted the expression \"including tax under section 4AB\" after the word \"made\".", ["4AB"],
     [span(FA24, 66, "the expression -including tax under section 4AB‖ shall be inserted")], "amendment", 2),
    ("seed-018", "When does the Finance Act 2026 come into force?",
     "Unless otherwise provided, on the first day of July, 2026.", ["July", "2026"],
     [span(FA26, 2, "come into force on the first day of July, 2026")], "provision_lookup", 1),
]

UNANSWERABLE = [
    ("seed-019", "What is the maximum unsecured personal loan a bank may extend under SBP's prudential regulations for consumer financing?",
     "unanswerable_out_of_corpus"),
    ("seed-020", "What fee does SECP charge to register a private limited company?", "unanswerable_out_of_corpus"),
]


def main() -> None:
    out = ROOT / "data" / "seed"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for qa_id, q, a, kf, ev, type_, hops in ITEMS:
        rows.append(QAItem(qa_id=qa_id, question=q, answer=a, key_facts=kf, evidence_spans=ev, type=type_,
                           hops=hops, answerable=True, split="seed"))
    for qa_id, q, type_ in UNANSWERABLE:
        rows.append(QAItem(qa_id=qa_id, question=q, answer="The corpus does not contain this information.",
                           key_facts=[], evidence_spans=[], type=type_, hops=0, answerable=False, split="seed"))
    with open(out / "qa_seed.jsonl", "w", encoding="utf-8") as f:
        f.writelines(r.model_dump_json() + "\n" for r in rows)
    print(f"{len(rows)} seed items -> {out / 'qa_seed.jsonl'}")


if __name__ == "__main__":
    main()
