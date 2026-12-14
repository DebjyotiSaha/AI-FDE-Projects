# Substation Intelligence Agent

An AI assistant for district-heating maintenance teams. Ask it about a substation in plain language. It answers from
the real operational data, a trained anomaly detector and the history of past faults. **Every number in an answer
comes from a tool, is cited, and is checked by code.**

Built on the public [PreDist dataset](https://doi.org/10.5281/zenodo.19496480): 93 substations from two
manufacturers, 10-minute measurements (2012–2020), and 73 fault reports with diagnosed causes and fixes.

> *"Was anything wrong with substation M1-28 in the week before 13 January 2020?"*
>
> **Yes.** The detector raised an alarm from 9 January (peak score 68.5 vs threshold 8.5) [T1], driven by the
> primary return temperature running below normal [T1]. A "no heat" fault was reported on 13 January [m1_e47].
> The detector catches 43% of faults, with false alarms in 14% of normal weeks [T1].
>
> *(In the app, the anomaly chart is drawn under the first sentence, and the Sources panel shows tool call T1,
> its data files and the raw result.)*

**What it can do**

| Question type | Example | How it is answered |
|---|---|---|
| Fleet | "Which substation has the most fault records?" | table lookup |
| One substation | "What do we know about M1-21?" | configuration, data gaps, typical load, fault history |
| Measurements | "Plot the return temperature at M2-10 in December 2018" | statistics and a chart from the 10-minute data |
| Health check | "Is something wrong with M2-10?" | anomaly detector + its measured reliability |
| Similar past cases | "Radiators cold, pump silent — seen before? What fixed it?" | semantic search over the fault records |
| Statistics | "How many leakages were reported, and why?" | filter and count, with a chart |
| Follow-ups | "And M1-22?" · "Show it as a chart" | the last two turns are used as context |

It declines questions outside the dataset (weather, prices, general knowledge). It reports a substation or record that
does not exist instead of inventing an answer.

**Screenshots**

<!-- Chat screenshot: save it as docs/images/chat.png, then remove these comment markers.
![Chat: an answer with an inline anomaly chart, check badge and sources](docs/images/chat.png)
-->

| Substation explorer (no AI, no cost) | How it works |
|---|---|
| ![Substation explorer: M1-28's fault history, measurements and anomaly score](docs/images/explorer.png) | ![How it works page: architecture, tool menu and measured reliability](docs/images/how_it_works.png) |

---

## How it works

```mermaid
flowchart LR
    U[User question] --> C{Answer cache}
    C -- hit --> A[Answer + sources]
    C -- miss --> G[LangGraph agent<br/>gpt-4o-mini]
    G -- tool calls --> M[MCP server<br/>8 tools]
    M --> D[(Processed data<br/>93 substations)]
    M --> NB[Anomaly detector<br/>normal-behaviour models]
    M --> R[Fault-record search<br/>embeddings + FAISS]
    M -- results + evidence ids --> G
    G --> V[Grounding check<br/>numbers & records vs tool results]
    V --> S[Store in cache<br/>if verified]
    S --> A
    A --> UI[Streamlit app<br/>answer, charts, sources, cost]
```

| Layer | What it is | Where |
|---|---|---|
| Data | Raw CSVs → cleaned Parquet per substation, reference tables, gap and coverage metadata | `notebooks/phase2_*`, `src/predist/data.py` |
| Anomaly detector | Per-substation normal-behaviour models (gradient-boosted regressors for heat power and return temperature) plus setpoint-tracking rules. Residuals are scored in robust-spread units, and an alarm is raised above a fixed threshold. Trained on the year before each window, without known faults | `phase4_05`, `src/predist/features.py`, `model.py` |
| Fault-record search (RAG) | One document per fault report (problem, cause, action, configuration). Uses `text-embedding-3-small` with a FAISS cosine index and a calibrated "no match" threshold. TF-IDF keyword search is the fallback | `phase5_06`, `src/predist/retrieval.py` |
| Tools | 8 typed functions with input validation, helpful errors, and a provenance block (data files, method, reliability) on every result | `src/predist/tools.py` |
| MCP server | Exposes the tools over the Model Context Protocol (stdio). The agent discovers them from the server | `mcp_server.py`, `src/predist/toolbox.py` |
| Agent | LangGraph graph: cache → LLM ⇄ tools (max 4 rounds) → grounding check → cache store | `phase7_08`, `src/predist/agent.py` |
| App | Chat page with inline charts and a Sources panel, a substation explorer, and a "How it works" page | `app.py`, `app_pages/` |
| Evaluation | 31 test questions with ground truth computed from the tools, plus follow-ups, cache traps and repeat runs | `phase9_09` |

### Trust controls

- **Facts only from tools.** The LLM never sees the raw data. It only sees tool results, each with an evidence id
  (`T1`, `T2`, …) to cite. Fault records are cited by id (`m1_e47`).
- **Grounding check in code.** Every number and record id in the answer must appear in a tool result, allowing for
  rounding and percentages. Every `[T#]` must refer to a real tool call. Answers that fail are shown with an amber
  "unverified" badge listing what could not be found.
- **Provenance.** Every tool result carries its source: arguments, data files, method, and for the detector, its
  measured reliability. The app shows it all in a Sources panel, including the raw result the LLM saw.
- **Honest detector.** Anomaly answers always state the detector's detection and false-alarm rates. It is presented
  as screening, not diagnosis. An alarm with no fault reported within 14 days is described as a possible false alarm.
- **Says what is not in the data.** Asked for details the records do not hold (technician, repair time, costs, live
  status, forecasts), it says so instead of offering a nearby field.

### Cost controls

- **Answer cache.** An exact match on the normalised question is reused at no cost. A semantic match is reused only
  if cosine similarity ≥ 0.95 **and** the substations, record ids, dates, months and problem types in the two
  questions are identical. Only verified answers are stored, and the cache is dropped when the system prompt,
  detector or search index changes.
- **Tool-result cache** for the expensive tools (signal summaries, anomaly scoring).
- **Small prompts.** Charts are stripped from tool results before the LLM sees them (it only learns that a chart
  exists). OpenAI's automatic prompt caching bills the fixed system prompt and tool menu at a discount.
- **Cost and token usage** are shown for every answer and for the session.

---

## Design decisions

The [original plan](docs/project_plan.md) listed candidate technologies before the data had been inspected. These
are the choices made once it had been, and why.

| Decision | Instead of | Why |
|---|---|---|
| **No fault-risk prediction model.** An anomaly detector with a measured reliability instead | a supervised "will this substation fail?" classifier (plan phase 6) | 73 fault reports across 93 substations, and only 49 usable as test cases, with 8 problem types. That is far too few positive examples to train and honestly validate a predictor without overfitting. The plan allowed for "an evidence-based decision not to model yet". A normal-behaviour model needs only normal data, which the dataset has in abundance, and the fault reports are kept for *evaluating* it. |
| **Normal-behaviour models per substation**, trained on the year before each window and excluding recorded events | one model for the whole fleet; Isolation Forest on raw signals | The substations differ in configuration (5 types), size and control settings, so "normal" is local. Predicting expected heat power and return temperature from outdoor temperature and time of day, week and year, and checking supply temperatures against their setpoints, says *which signal* is off and by how much. That explanation is what the agent passes on. |
| **Fixed alarm threshold, evaluated on labelled weeks** (49 fault cases, 65 normal weeks) | tuning per substation | One threshold can be explained and audited. Reporting detection *and* false-alarm rates with every score keeps the claim honest. |
| **Parquet files + pandas**, no database | SQLite / PostgreSQL | The data is 93 independent time series plus five small reference tables, read by substation and time window. Columnar files do this directly and stay easy to rebuild. A database would add a moving part without a query that needs it. |
| **One document per fault report, no chunking; FAISS exact index** | chunking + Chroma / Qdrant | 73 short reports fit in a few hundred kB. Exact cosine search over all of them takes microseconds, and a vector database server would add operations work for no gain. |
| **Calibrated "no match" threshold (0.263)** for the search | always returning the top 3 | Telling a dispatcher "no similar case found" is better than a confident-looking unrelated record. The threshold was set on everyday-language questions vs unrelated ones. |
| **Every calculation in a tool; the LLM only routes and explains** | letting the LLM compute from raw data | Numbers stay deterministic and testable, and the grounding check can verify every one of them. |
| **8 coarse tools behind MCP** | many small tools, or direct function calls | A short menu makes routing reliable (100% in the evaluation). MCP keeps the tools usable by any MCP client, not just this agent. |
| **gpt-4o-mini via the OpenAI API** | a local LLM | Cost was measured at about $0.57 per 1,000 questions, with 3.8 s median latency and reliable tool calling. Only tool results from a public dataset are sent. |
| **Semantic cache with an entity check** | a plain similarity cache | The evaluation showed why: "M1-28" vs "M2-28" questions score 0.967 similarity. Without the check, the cache would return the wrong substation's answer. |
| **Streamlit + Altair charts** | Plotly (in the plan) | Altair ships with Streamlit, and the charts here (lines and horizontal bars) need nothing more. |

---

## Results

### Agent evaluation (notebook 09, gpt-4o-mini, 45 answers, total cost US$0.026)

| Metric | Result | Target |
|---|---|---|
| Right tool chosen | **100%** (27) | ≥ 90% |
| Right arguments (substation, problem, dates) | **100%** (13) | ≥ 90% |
| Expected facts in the answer | **100%** (24) | ≥ 80% |
| Passed the grounding check | **100%** (31) | ≥ 90% |
| Out-of-scope questions declined | **100%** (3) | 100% |
| Non-existent substations / records reported, not invented | **100%** (3) | 100% |
| Chart placed when the user asked for one | **100%** (2) | 100% |
| Follow-up questions resolved | **100%** (3 chats) | 100% |
| Same tools and facts over 3 runs | **100%** (4 questions) | ≥ 75% |
| Cache: wrong answer reused | **0** of 10 traps | 0 |
| Cache: genuine rewordings reused | **5 of 5** | — |
| Cost per answered question | **US$0.00057** (≈ $0.57 per 1,000) | ≤ $0.002 |
| Latency, median / p95 | **3.8 s / 6.7 s** | p95 ≤ 15 s |
| Citation coverage, per sentence | **52%** | ≥ 90% — *not met, see limits* |

The expected facts are not hand-typed: each test question's ground truth comes from calling the tools directly,
with no LLM involved. The cache traps include pairs *above* the 0.95 similarity cut-off: M1-28 vs M2-28 (0.967),
December 2018 vs 2019 (0.985), 13 vs 14 January (0.987). Only the entity check stopped those from reusing a wrong
answer. Full results: `data/processed/eval/scorecard.json` and `results.json`.

**Spot check, 14 Dec 2026** (`docs/demo_evaluation_sheet.xlsx`). 7 questions the agent should decline or answer with
"that is not in the data": Greenwich work orders, overdue PPM tasks, "is M1-28 OK right now?", "will M2-4 fail next
month?", a technician's name, energy cost, and a non-existent manufacturer. 5 of 7 passed at first. After the prompt
and tool fixes, all 7 and the 6 demo questions passed (13 of 13). The scorecard above was produced before these
changes; re-run notebook 09 to refresh it.

### Anomaly detector (notebook 05, 49 fault cases, 65 normal weeks)

| | |
|---|---|
| Faults detected in the week before the report | **43%** |
| Normal weeks with a false alarm | **14%** |
| Median warning before the customer report | **88 h** |
| Detection by problem | no heat 58% · no hot water 50% · leakage 29% · not enough heat 14% |

### Fault-record search (notebook 06)

| | Semantic | Keyword |
|---|---|---|
| Hit rate @3, technician-style queries (leave-one-out, 57 queries over the 73 records) | 75% | 81% |
| Hit rate @3, everyday-language queries | **60%** | 38% |

Keyword search is slightly better when the query uses the technicians' own words. Semantic search is much better for
the way residents and dispatchers actually describe problems, so it is the default, with keyword search as the
fallback.

---

## Run it

**1. Install** (Python 3.13 tested)

```bash
pip install -r requirements.txt
```

**2. Add an OpenAI API key.** Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`. The key is used for the
agent (`gpt-4o-mini`) and for the search embeddings.

**3. Get the data.** Choose one:

- **Quick: use the processed data in this repo.** The reference tables, detector, search index and evaluation
  results are already in `data/processed/`. The 93 time series are split into `data/zips/` (each part under GitHub's
  25 MB limit). Extract every part into `data/processed/timeseries/`:

  ```powershell
  Get-ChildItem data/zips/*.zip | ForEach-Object { Expand-Archive $_ -DestinationPath data/processed/timeseries -Force }
  ```

- **Full rebuild from the source.** Download `predist_dataset.zip` from
  [Zenodo](https://doi.org/10.5281/zenodo.19496480), extract it to `predist_dataset/` in the project folder, then
  run the notebooks in the order below.

**4. Start the app**

```bash
streamlit run app.py
```

**5. Run the tests** (no API key needed, about 5 seconds)

```bash
python -m pytest
```

47 tests cover:

- **the grounding check:** invented numbers, records and evidence ids are flagged
- **the cache:** wrong reuse is blocked even at similarity 1.0, and old entries are dropped when the data version changes
- **every tool:** results, provenance, and an error with a hint for bad input
- **the agent, with a scripted fake LLM:** tool loop, citations, cache hits, follow-ups, tool errors and the tool budget
- **the MCP server:** it returns the same results as a direct call

The OpenAI key loader is disabled inside the tests, so they never spend money. Tests that need the time series are
skipped until `data/zips` is extracted.

### Notebooks

| Notebook | Builds |
|---|---|
| `01`–`06` | Dataset discovery: files, time series, fault records, joins, data-quality register, open questions (write-ups in `docs/`) |
| `phase2_01_read_reference_tables` | Clean reference tables → `data/processed/reference/` |
| `phase2_02_time_series` | Cleaned 10-minute time series, coverage and gaps → `data/processed/timeseries/`, `metadata/` |
| `phase2_03_first_look` | What normal and faulty behaviour look like |
| `phase2_04_features_and_splits` | Features and train/test cases for the detector → `model/cases.parquet` |
| `phase4_05_normal_behaviour_model` | The anomaly detector and its evaluation → `model/detector_config.json`, `case_scores.parquet` |
| `phase5_06_fault_record_search` | Embeddings, FAISS index, threshold calibration → `data/processed/rag/` (uses the API: a fraction of a cent) |
| `phase6_07_mcp_tools` | The 8 tools, tested directly and through the MCP server |
| `phase7_08_agent` | The agent, grounding check, cache and cost tracking (≈ US$0.01) |
| `phase9_09_evaluation` | The scorecard above → `data/processed/eval/` (≈ US$0.03) |

### Project structure

```text
├── app.py                  Streamlit entry point (pages in app_pages/)
├── mcp_server.py           MCP server exposing the tools over stdio
├── src/predist/
│   ├── data.py             loading the processed data
│   ├── features.py         detector features, rules and case splits
│   ├── model.py            normal-behaviour models and scoring
│   ├── retrieval.py        fault-record documents, embeddings, FAISS / TF-IDF search
│   ├── tools.py            the 8 tools with validation and provenance
│   ├── toolbox.py          MCP client (and an in-process toolbox for tests)
│   ├── agent.py            LangGraph agent, system prompt, cost tracking
│   ├── grounding.py        the answer check
│   └── cache.py            exact + semantic answer cache with the entity check
├── app_pages/              chat, substation explorer, how it works
├── tests/                  pytest suite (no API key needed)
├── notebooks/              the build, in order (see above)
├── data/processed/         processed data, detector, search index, evaluation results
├── data/zips/              the time series, split for GitHub
├── docs/                   dataset findings, project plan, demo evaluation sheet, screenshots
└── scripts/                make_data_zips.py
```

---

## Known limits

- **Citations are per paragraph, not per line.** gpt-4o-mini usually cites once after a list instead of on every
  bullet (52% of factual sentences, 76% of paragraphs). Every number is still checked against the sources, and the
  Sources panel always lists every tool call behind an answer. A missing label only matters when an answer combines
  several tool results.
- **The grounding check proves a number exists in the sources, not that it is attached to the right fact.** "The
  threshold is 68.5" would pass if 68.5 appears anywhere in the evidence. Numbers the LLM calculates itself, such as
  sums or unit conversions, are flagged even when they are correct.
- **The detector is a screening tool.** It catches 43% of reported faults and only 29% of leaks, and raises a false
  alarm in 14% of normal weeks. It was evaluated on 49 fault cases.
- **Small evaluation set.** 31 questions, 3 follow-up chats and 15 cache pairs catch regressions; they do not prove
  reliability in general. Re-run notebook 09 after any change to the prompt, tools or model.
- **Historical data only.** "Now" means the end of a substation's data (2020 at the latest). There is no live
  connection. "Is M1-28 OK right now?" is answered from the last week of data and says it is not a live status.
- **Prompt rules are followed most of the time, not always.** A spot check of "not in the data" questions
  (`docs/demo_evaluation_sheet.xlsx`) found two answers that broke the rules: a July 2020 screening alarm reported as
  a current problem, and an anomaly window offered as a "repair duration" the records do not contain. Both were fixed
  with sharper prompt rules (3, 4 and 1), and the re-run passed 13 of 13. The answer check cannot catch this kind of
  mistake, because the numbers were real.
- **Semantic cache blind spot.** Two questions with the same entities but opposite meaning ("most" vs "fewest"
  faults) are separated only by the similarity threshold. In the test this pair scored 0.927, below the cut-off.

---

## Data and credit

PreDist Dataset — *Operational data of district heating substations labelled with faults and maintenance
information*, v2, by C. Roelofs, E. Bastidas Guevara, T. Hugo, S. Faulstich and A. Cadenbach (Fraunhofer IEE), with
data from enercity AG. Zenodo, 2026. [doi:10.5281/zenodo.19496480](https://doi.org/10.5281/zenodo.19496480).
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The processed files in `data/` are derived
from it.

Described in: *Enabling Predictive Maintenance in District Heating Substations: A Labelled Dataset and Fault
Detection Evaluation Framework based on Service Data*, Energy (2026),
[doi:10.1016/j.energy.2026.141178](https://doi.org/10.1016/j.energy.2026.141178).

## Licence

The code is released under the [MIT License](LICENSE). The dataset keeps its own CC BY 4.0 licence (above).

This is an independent portfolio project and is not affiliated with Fraunhofer IEE or enercity AG.
