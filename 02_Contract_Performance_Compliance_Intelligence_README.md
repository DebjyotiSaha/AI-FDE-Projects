# Contract Performance & Compliance Intelligence Platform

**Purpose:** Connect contractual obligations and SLAs to operational performance, evidence submissions, breaches and remediation actions.

**Datasets / sources**
- [CUAD](https://www.atticusprojectai.org/cuad) – source clauses and obligations.
- [ContractNLI](https://stanfordnlp.github.io/contract-nli/) – evidence-based contract interpretation.
- [UK Contracts Finder](https://www.contractsfinder.service.gov.uk/) – public contract metadata and award context.
- [Faker](https://faker.readthedocs.io/) – synthetic suppliers, monthly KPI results, evidence and breach histories.
- [UK Government Service Manual](https://www.gov.uk/service-manual) – service measurement and reporting design context.

No single open dataset reliably joins signed clauses to actual supplier SLA performance. Build a synthetic operational layer linked to public contract text.

**Data model:** contracts → obligations → SLA definitions → measurement periods → KPI observations → evidence → breach events → remediation actions. Define each KPI's numerator, denominator, target, tolerance, exclusions, period and evidence source.

**Architecture**
```mermaid
flowchart TD
 A[Contracts] --> B[Clause and obligation extraction]
 C[Operational events and KPI feeds] --> D[Ingestion and data quality]
 E[Evidence documents] --> D
 B --> F[Obligation and SLA registry]
 D --> G[Curated performance model]
 F --> H[Deterministic KPI rules]
 G --> H
 H --> I[Breach and compliance events]
 I --> J[Trend analytics and action workflow]
 F --> K[Clause retrieval]
 K --> L[Evidence-grounded assistant]
 J --> M[Dashboard and alerts]
 L --> M
```

**Development process**
1. Define contract, supplier, obligation, KPI, evidence, breach and remediation entities.
2. Download CUAD/ContractNLI and extract candidate obligations with source references.
3. Generate synthetic monthly performance and evidence records.
4. Define measurable SLA formulas, target, tolerance, reporting frequency and exclusions.
5. Ingest operational events; map records to supplier, contract, site and period.
6. Add data-quality checks for missing, late, duplicated and unmapped evidence.
7. Calculate KPIs using version-controlled SQL/Python rules—not LLM arithmetic.
8. Generate breach events with observed value, threshold, period and supporting records.
9. Add recurrence and trend analysis; distinguish non-compliance from inability to assess.
10. Add clause retrieval and cited explanations.
11. Build dashboard, alert queue and remediation workflow.
12. Test formulas against hand-calculated cases, including boundaries and missing data.

**Example questions**
- Which contracts are failing an SLA this month?
- Which suppliers have repeated breaches?
- What obligations are due and what evidence is missing?
- Which breaches may trigger escalation or service credits?
- Show the clause and calculation behind this compliance status.
- Which suppliers are improving or deteriorating?

**Controls / done:** Human approval for formal breach notices and credits; retain rule versions and evidence. Done when contract owners can trace each compliance result to both the clause and underlying operational records.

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
