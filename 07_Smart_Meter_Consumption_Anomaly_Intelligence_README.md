# Smart Meter & Consumption Anomaly Intelligence

**Purpose:** Detect abnormal consumption, missing/late readings, flatlined meters and changes in usage patterns. Alerts prioritise investigation; they do not prove a meter fault or leak.

**Datasets / sources**
- [Low Carbon London smart-meter trial data](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households) – half-hourly household electricity consumption.
- [UK Power Networks Open Data](https://ukpowernetworks.opendatasoft.com/) – UK network and energy datasets.
- [UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) – multi-customer electricity load time series.
- [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) – household power measurements.
- [Met Office DataPoint](https://www.metoffice.gov.uk/services/data/datapoint) – weather context; check access/service terms.

London data is household electricity, not district-heat meter data. Add a synthetic heat-meter extension with heat kWh, flow rate, flow/return temperatures and meter status.

**Architecture**
```mermaid
flowchart TD
 A[Meter readings] --> B[Batch/API ingestion]
 C[Weather and calendar] --> B
 B --> D[Time-series store]
 D --> E[Quality checks and interval alignment]
 E --> F[Features and consumption baselines]
 F --> G[Rules and anomaly models]
 G --> H[Anomaly events and confidence]
 H --> I[Prioritised investigation queue]
 F --> J[Consumption analytics]
 I --> K[Dashboard and assistant]
 J --> K
```

**Development process**
1. Download London smart-meter and UCI load data; inspect cadence, units, missingness and terms.
2. Define meter, site, timestamp, reading, unit, quality flag and source schema.
3. Create synthetic heat-meter records if heat-network behaviours are required.
4. Validate time zones, daylight-saving transitions, duplicates, negative/impossible values and missing intervals.
5. Build profiles by meter, day type, season and weather.
6. Implement rules for missing intervals, flatline, spikes, drops and repeated readings.
7. Add robust statistical baselines, rolling quantiles, decomposition and forecast residuals.
8. Compare ML anomaly detection (e.g. Isolation Forest) against simpler baselines.
9. Emit events with anomaly type, severity, confidence, expected/observed values and time window.
10. Prioritise by persistence, magnitude, affected usage and operational context.
11. Build site/meter dashboards and investigation outcome capture.
12. Test using injected anomalies and manually reviewed examples; measure precision, recall, detection delay and false-alert rate.

**Example questions**
- Which meters have stopped reporting?
- Which meters show unusual spikes or flatlines?
- Which buildings have changed their consumption profile?
- Which anomalies remain after weather adjustment?
- Which sites should be investigated first?
- What evidence triggered this alert?
- How does consumption compare with the same period last year?

**Controls / done:** Preserve raw readings; distinguish data-quality alerts from usage anomalies; protect household-level data. Done when users can inspect meter history, explainable alerts and investigation outcomes.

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
