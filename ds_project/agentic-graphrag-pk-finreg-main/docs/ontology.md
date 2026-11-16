# KG ontology (issue #21)

Resolves #56 (Regulator / Regulation / Provision nodes), #57 (RequiredDocument), #58 (provenance on
every edge) and #59 (AMENDS / SUPERSEDES, effective_date, status). The contract is
`src/contracts/models.py` (`Node`, `Edge`).

## Node types

| Type | What it is | Id scheme | Made by |
|---|---|---|---|
| `Regulator` | FBR, SBP, SECP | `reg:FBR` | rules |
| `Regulation` | one source document: an ordinance, rules, Finance Act, circular or bank schedule of charges. `properties.status` is `active` / `superseded`, plus `version_date`, `doc_type` | `doc:<doc_id>` | rules |
| `Provision` | one section of a statute (`s.149 Salary`) or schedule part. `properties`: `number`, `title`, `path`, `pages`, `chunk_ids` | `prov:<doc_id>:<number>` | rules |
| `Entity` | an actor: a bank, a taxpayer class ("non-resident person", "banking company") | `ent:<slug>` | rules (banks), LLM |
| `Product` | a bank product or service line from a schedule ("Letter of Credit opening commission") | `prod:<doc_id>:<path-hash>` | rules |
| `Metric` | one value with its unit: a fee, rate, threshold or limit, copied verbatim | `met:<hash>` | rules (tables), LLM (text) |
| `Condition` | a condition or exception in words ("if the deposit remains for 14 days") | `cond:<hash>` | LLM |
| `RequiredDocument` | a document a person must supply (CNIC, NICOP, proof of income, prescribed form) | `doc_req:<slug>` | LLM |

## Relations

| Relation | From → To | Meaning |
|---|---|---|
| `PART_OF` | Provision/Product → Regulation | structure |
| `GOVERNED_BY` | Regulation → Regulator, Product → Entity (bank), Regulation (bank schedule) → Entity (bank) | who issues / regulates |
| `APPLIES_TO` | Provision/Metric → Entity | who the rule binds |
| `REQUIRES_DOC` | Provision/Product → RequiredDocument | documents needed |
| `CONDITIONED_ON` | Provision/Metric → Condition | applies only if |
| `EXCEPTED_IF` | Provision/Metric → Condition | doesn't apply if |
| `LIMIT_SET_TO` | Provision/Product → Metric | the value set (fee, rate, limit) |
| `AMENDS` | Regulation (Finance Act) → Provision | amendment, with `effective_date` = the act's year/date when stated |
| `SUPERSEDES` | Regulation → Regulation | newer schedule of the same bank and product line replaces the older one |

## Provenance (every edge)

`chunk_id` (child chunk the fact came from), `section`, `page`, `extractor`
(`rules:structure`, `rules:table`, `rules:amend-footnote`, `rules:amend-act`, `llm:<model>`),
`confidence` (1.0 for structure/table rules, 0.9 for amendment regexes, the LLM's evidence check
otherwise). Edges whose evidence string is not found in the source chunk are dropped.

## Status and time

- `Regulation.properties.status`: a bank schedule is `superseded` when a later period of the same
  bank and family (conventional SOBC vs Islamic ISOBC) exists. Traversal skips superseded
  regulations unless the question names a period.
- `AMENDS.effective_date`: year of the amending Finance Act, or the "with effect from" date when
  the text gives one.
