"""Hand-seeded alias dictionary for canonicalisation (issue #26). canonical -> aliases (lower-case)."""

ENTITY_ALIASES: dict[str, list[str]] = {
    "non-resident person": ["non-resident", "non resident person", "non-residents", "non-resident persons",
                            "non-resident taxpayer"],
    "resident person": ["resident", "resident individual", "resident persons", "resident taxpayer"],
    "individual": ["individuals", "natural person"],
    "association of persons": ["aop", "aops", "association of person"],
    "company": ["companies", "public company", "private company"],
    "banking company": ["bank", "banks", "banking companies", "scheduled bank", "commercial bank"],
    "employer": ["employers", "every employer"],
    "employee": ["employees", "salaried person", "salaried individual"],
    "withholding agent": ["withholding agents", "prescribed person", "prescribed persons"],
    "taxpayer": ["taxpayers", "person", "persons", "every person"],
    "active taxpayer": ["filer", "filers", "person appearing in the active taxpayers' list", "atl"],
    "non-active taxpayer": ["non-filer", "non-filers", "person not appearing in the active taxpayers' list"],
    "commissioner": ["commissioner inland revenue", "the commissioner"],
    "board": ["federal board of revenue", "fbr", "the board"],
    "builder": ["builders"],
    "developer": ["developers"],
    "exporter": ["exporters"],
    "importer": ["importers"],
    "senior citizen": ["senior citizens"],
    "customer": ["customers", "account holder", "account holders", "client", "clients"],
    "non-resident pakistani": ["overseas pakistani", "overseas pakistanis", "non-resident pakistanis"],
}

DOC_ALIASES: dict[str, list[str]] = {
    "CNIC": ["computerized national identity card", "computerised national identity card", "national identity card",
             "valid cnic", "copy of cnic", "nic"],
    "NICOP": ["national identity card for overseas pakistanis", "nicop card"],
    "NTN": ["national tax number", "ntn certificate"],
    "passport": ["valid passport", "copy of passport"],
    "proof of income": ["income proof", "salary slip", "salary certificate"],
    "certificate of deduction": ["certificate of collection or deduction", "withholding certificate",
                                 "certificate of tax deducted"],
    "return of income": ["income tax return", "return"],
    "wealth statement": ["statement of assets and liabilities"],
    "bank statement": ["account statement", "statement of account"],
    "prescribed form": ["form prescribed", "in the prescribed form"],
}


def alias_index(table: dict[str, list[str]]) -> dict[str, str]:
    idx = {}
    for canon, als in table.items():
        idx[canon.lower()] = canon
        for a in als:
            idx[a.lower()] = canon
    return idx
