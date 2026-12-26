# Variation & Change Order Intelligence

**Purpose:** Track contract variations from request to approval; compare changes with baseline scope and quantify cumulative cost and schedule impact.

**Datasets / sources**
- [Open Contracting Data Standard](https://standard.open-contracting.org/) – structured procurement and contract data model.
- [OCDS Data Registry](https://data.open-contracting.org/) – country/publisher datasets.
- [UK Contracts Finder](https://www.contractsfinder.service.gov.uk/) – award and procurement context.
- [CUAD](https://www.atticusprojectai.org/cuad) – commercial clauses, including amendment/change-control language.
- [Faker](https://faker.readthedocs.io/) – synthetic change requests, quotations, approvals and outcomes.

Open datasets rarely contain full change-order workflows and negotiated amounts. Create linked synthetic variation records.

**Data model:** baseline contract/scope, variation request, line items, cost estimate, schedule impact, supporting documents, approval history, approved value and cumulative variation value.

**Architecture**
```mermaid
flowchart TD
 A[Baseline contract and scope] --> B[Contract extraction]
 C[Variation requests and quotations] --> D[Document ingestion]
 D --> E[Structured extraction]
 B --> F[Baseline model]
 E --> G[Variation register]
 F --> H[Scope and clause comparison]
 G --> H
 G --> I[Cost and schedule calculations]
 H --> J[Governance and evidence checks]
 I --> J
 J --> K[Approval queue and commercial dashboard]
 H --> L[Cited change assistant]
 K --> L
```

**Development process**
1. Define baseline and variation schemas with immutable version history.
2. Inspect OCDS/Contracts Finder fields; use them for context rather than assuming they provide change orders.
3. Generate synthetic contracts and variation histories with approved, rejected, withdrawn and superseded cases.
4. Ingest baseline scope, change requests, quotations and supporting documents.
5. Extract reason, scope, requested cost, schedule impact, requester, dates and approvers.
6. Compare proposed scope with baseline using structured diffs and document comparisons.
7. Calculate approved and proposed values, cumulative changes and percentage of original contract value.
8. Calculate schedule impact where sufficient data exists.
9. Apply approval thresholds, delegated authority and required-evidence rules.
10. Flag duplicates, unusual cumulative values and missing approvals for human review.
11. Build dashboard and full approval audit trail.
12. Test calculations, status transitions and source-document traceability.

**Example questions**
- Which variations are awaiting approval and who owns them?
- What is cumulative approved change value versus original contract value?
- Which contracts exceed the change-control threshold?
- Which requests lack quotations or technical justification?
- How much schedule impact is attributable to approved variations?
- Compare the original scope with this proposed change.

**Controls / done:** Separate proposed, approved and invoiced amounts; no automated approval; preserve every version. Done when users can trace a change from request through approval and see its cost/time impact.

## Suggested repository layout

```text
project-name/
  data/raw/
  data/processed/
  notebooks/
  src/ingestion/
  src/processing/
  src/models_or_rules/
  src/evaluation/
  app/
  tests/
  README.md
```
