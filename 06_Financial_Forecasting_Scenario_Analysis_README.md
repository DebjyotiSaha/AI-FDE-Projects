# Financial Forecasting & Scenario Analysis

**Purpose:** Forecast revenue, cost, cash flow or margin and allow users to compare a baseline with explicit what-if assumptions and uncertainty ranges.

**Datasets / sources**
- [M5 Forecasting dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) – daily retail sales, calendar and pricing features; registration/competition terms may apply.
- [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) – transaction-level retail data.
- [FRED API](https://fred.stlouisfed.org/docs/api/fred/) – macroeconomic time series.
- [SEC Companyfacts API](https://www.sec.gov/edgar/sec-api-documentation) – public-company financial facts.
- [Faker](https://faker.readthedocs.io/) – synthetic monthly GL, budgets and scenario drivers.

M5 is retail demand, not corporate finance. Use it to practise forecasting methods, then create a synthetic monthly finance dataset with revenue, labour, energy, maintenance, inflation and interest drivers.

**Architecture**
```mermaid
flowchart TD
 A[Actuals / budgets / drivers] --> B[Ingestion]
 C[Calendar and external indicators] --> B
 B --> D[Feature store]
 D --> E[Baseline forecasting models]
 E --> F[Backtesting and model selection]
 F --> G[Forecast store and intervals]
 H[Scenario assumptions] --> I[Scenario engine]
 G --> I
 I --> J[Sensitivity and scenario comparison]
 J --> K[Dashboard]
 L[Question router] --> M[Approved forecast/scenario tools]
 M --> G
 M --> I
 K --> L
```

**Development process**
1. Choose target, monthly grain, dimensions and forecast horizon.
2. Download M5/UCI data for method practice; retrieve relevant FRED indicators.
3. Generate synthetic finance actuals and budgets.
4. Define fiscal calendar, missing-period policy, outlier treatment and known future drivers.
5. Establish naive and seasonal-naive baselines.
6. Engineer lag, rolling, calendar, seasonal and external-driver features.
7. Use chronological splits and rolling-origin backtesting; never random-shuffle time series.
8. Compare ETS/SARIMA and suitable ML models; select by out-of-sample performance.
9. Produce prediction intervals and assess interval coverage.
10. Build scenario calculations using explicit driver assumptions, separate from statistical forecasts.
11. Add sensitivity analysis and hierarchical reconciliation.
12. Build dashboard and an assistant that calls approved forecast/scenario tools.
13. Track forecast error by segment and horizon; monitor drift and version models.

**Example questions**
- What are expected revenue, costs and margin next quarter?
- How does the forecast compare with budget?
- What if energy costs rise by 10%?
- What if revenue falls 5% and labour costs rise 3%?
- Which assumptions have the greatest impact on margin?
- Show base, optimistic and downside scenarios.
- How uncertain is the forecast for each cost category?

**Controls / done:** Clearly label statistical forecasts versus user-defined scenarios; track model/data/assumption versions. Done when users can compare scenarios, inspect uncertainty and trace outputs to a forecast run.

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
