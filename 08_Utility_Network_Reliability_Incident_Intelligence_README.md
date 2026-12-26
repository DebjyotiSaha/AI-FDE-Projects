# Utility Network Reliability & Incident Intelligence

**Purpose:** Analyse outages, network incidents, asset failures and restoration performance; identify recurring patterns and prioritise engineering investigation.

**Datasets / sources**
- [UK Power Networks Open Data](https://ukpowernetworks.opendatasoft.com/) – UK distribution network datasets; inspect individual dataset metadata.
- [Ofgem RIIO-ED2 electricity distribution](https://www.ofgem.gov.uk/energy-policy-and-regulation/policy-and-regulatory-programmes/network-price-controls-2021-2028-riio-2/electricity-distribution-riio-2) – regulatory and network performance context.
- [US EIA Form 861](https://www.eia.gov/electricity/data/eia861/) – utility data, including reliability-related measures in relevant tables.
- [DOE OE-417 incident reports](https://www.oe.netl.doe.gov/OE417.aspx) – major electric emergency and disturbance reports.
- [NREL Open Energy Data Initiative](https://data.openei.org/) – supplementary energy-system datasets.
- [Faker](https://faker.readthedocs.io/) – synthetic assets, incidents, work orders and maintenance histories.

Public data is mainly electricity-grid oriented and may not represent district-heating failures. For a heat-network prototype, generate synthetic assets, outage events, alarms, work orders, affected sites and failure modes; keep this separate from external benchmark data.

**Architecture**
```mermaid
flowchart TD
 A[Incident and outage logs] --> B[Ingestion and standardisation]
 C[Asset register and topology] --> B
 D[Work orders and maintenance] --> B
 B --> E[Unified asset-event model]
 E --> F[Quality checks and event linkage]
 F --> G[Reliability KPI engine]
 F --> H[Recurrence and failure-pattern analytics]
 H --> I[Transparent risk prioritisation]
 G --> J[Reliability dashboard]
 I --> J
 H --> K[Evidence-grounded investigation assistant]
 J --> K
```

**Development process**
1. Choose electricity-distribution benchmarking or synthetic district-heating network as the target.
2. Download EIA-861, OE-417 and relevant UKPN/OEDI data; record exact dataset, scope, definitions and terms.
3. Generate synthetic heat-network assets/incidents if relevant real data is unavailable.
4. Define incident ID, asset/site ID, start/end, duration, cause, severity, affected customers/sites and linked work order.
5. Define asset type, age, criticality, zone and parent/child relationships.
6. Standardise event categories and timestamps; resolve duplicates and missing restoration times.
7. Link incidents to assets, sites and work orders with documented confidence.
8. Calculate valid measures such as incident frequency, outage duration and mean time to restore. Calculate SAIDI/SAIFI only when required denominators and definitions exist.
9. Analyse recurrence by asset type, age, location, cause and maintenance history.
10. Create transparent priority ranking using recurrence, duration, impact, criticality and data confidence.
11. Only test predictive failure models if enough labelled history exists; otherwise keep the product descriptive/diagnostic.
12. Build dashboard/map, incident trends and asset investigation queue.
13. Add retrieval over incident notes and work orders; cite records and label root-cause suggestions as hypotheses.
14. Validate KPI calculations, event linkage and priority rankings with engineering reviewers.

**Example questions**
- Which assets have the highest incident frequency?
- Which sites experience the longest interruptions?
- What are the most common incident categories?
- Are repeat incidents associated with asset age or type?
- Which incidents have the longest restoration times?
- Which assets have repeated failures despite recent maintenance?
- What evidence supports prioritising this asset?

**Controls / done:** Document metric definitions; do not compare UK/US measures without reconciling definitions; root-cause suggestions require engineering review. Done when users can inspect incident history, reliability trends and a transparent investigation-priority list.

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
