# Financial Performance Intelligence Agent

**Purpose:** A tool-using finance analysis agent that answers questions from governed actuals, budgets, forecasts and management metrics. Calculations must come from approved SQL/Python tools.

**Datasets / sources**
- [Maven Analytics Data Playground](https://www.mavenanalytics.io/data-playground) – practice business/financial datasets; check current catalogue.
- [SEC Companyfacts API](https://www.sec.gov/edgar/sec-api-documentation) – public-company XBRL facts.
- [SEC Financial Statement Data Sets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) – structured filing data.
- [FRED API](https://fred.stlouisfed.org/docs/api/fred/) – macroeconomic context.
- [Faker](https://faker.readthedocs.io/) – synthetic general ledger and budget records.

Public-company accounts are not private management accounts. Create a synthetic GL/budget layer with account, cost centre, department, entity, posting date, debit/credit, budget and currency fields.

**Architecture**
```mermaid
flowchart TD
 A[GL / ERP / budgets] --> B[Secure ingestion]
 B --> C[Validation and reconciliation]
 C --> D[Finance warehouse and semantic model]
 D --> E[Approved metric and SQL tools]
 E --> F[Agent planner and tool router]
 F --> G[Read-only query execution]
 G --> H[Calculation and chart tools]
 H --> I[Explanation with result provenance]
 I --> J[Finance chat and dashboard]
```

**Development process**
1. Define chart of accounts, fiscal calendar, entities, cost centres and currency rules.
2. Obtain a practice dataset and create synthetic GL/budget records.
3. Validate transaction uniqueness, period completeness and debit/credit reconciliation.
4. Build a star schema for transactions, budgets, forecasts and dimensions.
5. Define governed metrics: revenue, direct cost, gross margin, OPEX, budget variance and variance percentage.
6. Build parameterised, read-only SQL tools for approved metrics.
7. Implement agent routing: classify question → choose tool → validate parameters → execute → return structured result.
8. Add variance decomposition, period comparison and chart tools.
9. Add narrative explanation tied to exact result rows and metric definitions.
10. Enforce row-level access and audit every query.
11. Create a golden test set of finance questions with expected SQL results and numeric answers.
12. Reconcile pilot outputs against source finance reports.

**Example questions**
- What is actual versus budget this month and year to date?
- Which departments have the largest adverse cost variances?
- What explains the movement in operating margin?
- Which cost centres are trending above budget?
- Compare this quarter with the same quarter last year.
- What happens to operating profit if energy costs rise by 8%?
- Show the transactions behind this variance.

**Controls / done:** Semantic definitions, access checks and reconciliation are mandatory. The LLM must not invent figures or execute unrestricted write SQL. Done when finance users receive traceable, reconciled answers and charts.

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
