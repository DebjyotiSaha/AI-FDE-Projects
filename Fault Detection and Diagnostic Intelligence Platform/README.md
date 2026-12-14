# HVAC Fault Intelligence & Diagnostic Agent

## Project overview

This project aims to build a reusable HVAC Fault Detection and
Diagnostic Intelligence platform. It will ingest HVAC sensor time-series
data, detect abnormal equipment behaviour, identify likely faults,
explain supporting evidence, retrieve technical knowledge and help
maintenance engineers investigate issues.

The initial implementation will use the LBNL Single-Duct Air Handling
Unit (SD-AHU) dataset. The architecture will then be extended
progressively to the other equipment categories.

**Core principle:** numerical detection and classification belong to
analytical/ML components. The LLM does not replace these models or
independently invent diagnoses. The agent coordinates tools, retrieves
supporting documentation and communicates evidence, uncertainty and
possible next checks.

## Dataset catalogue

The following seven LBNL equipment categories are in the planned project
scope. Each official page provides access to its dataset download and
associated documentation.

  --------------------------------------------------------------------------------------------------------------------------------
  \#                      Dataset                 Official download page
  ----------------------- ----------------------- --------------------------------------------------------------------------------
  1                       Single-Duct Air         [LBNL SD-AHU](https://faultdetection.lbl.gov/dataset/simulated-sd-ahu/)
                          Handling Unit (SD-AHU)  

  2                       Chiller Plant           [LBNL Chiller
                                                  Plant](https://faultdetection.lbl.gov/dataset/simulated-chiller-plant/)

  3                       Boiler Plant            [LBNL Boiler
                                                  Plant](https://faultdetection.lbl.gov/dataset/simulated-boiler-plant/)

  4                       Rooftop Unit (RTU)      [LBNL RTU](https://faultdetection.lbl.gov/dataset/rtu/)

  5                       Dual-Duct Air Handling  [LBNL DD-AHU](https://faultdetection.lbl.gov/dataset/simulated-dd-ahu-dataset/)
                          Unit (DD-AHU)           

  6                       Fan-Powered VAV         [LBNL FPU](https://faultdetection.lbl.gov/dataset/simulated-fpu/)
                          Terminal Unit (FPU)     

  7                       Fan Coil Unit (FCU)     [LBNL
                                                  FCU](https://faultdetection.lbl.gov/dataset/simulated-fan-coil-unit-data-set/)
  --------------------------------------------------------------------------------------------------------------------------------

Additional resources: - [LBNL FDD dataset
catalogue](https://faultdetection.lbl.gov/data/) - [Open Energy Data
Initiative dataset
collection](https://data.openei.org/submissions/5763) - [LBNL labelled
HVAC dataset research
paper](https://eta-publications.lbl.gov/sites/default/files/a_labeled_dataset_for_building_hvac_systems.pdf)

The LBNL portal may list additional resources beyond these seven
categories, including combined AHU/RTU data. The seven categories above
define this project's initial scope.

### Download strategy

The project is designed to support all seven categories, but development
begins with SD-AHU only. Initially download: 1. The SD-AHU CSV ZIP
archive. 2. The SD-AHU inventory PDF. 3. The Brick Schema TTL file
(optional).

Do not download all seven archives at the outset. They are large, and
different equipment types have different sensors, operating
characteristics and fault definitions. Add the remaining datasets
progressively after validating the first workflow.

Keep original source data unchanged and normally out of version control.
Record source URLs, download dates and applicable licence information.

## Proposed architecture

``` mermaid
flowchart TD
    A["LBNL HVAC datasets: AHU, RTU, Chiller, Boiler, VAV, FCU"] --> B["Data ingestion"]
    B --> C["Raw storage: CSV / Parquet"]
    C --> D["Data quality and validation"]
    D --> E["Canonical HVAC data model"]
    E --> F["Time-series processing and feature engineering"]
    F --> G["Analytics and ML layer"]
    G --> G1["Anomaly detection"]
    G --> G2["Fault classification"]
    G --> G3["Severity estimation"]
    G --> G4["Model evaluation"]
    H["HVAC documentation and fault guides"] --> I["Knowledge processing"]
    I --> J["Chunking, embeddings and vector database"]
    K["Engineer question"] --> L["LangGraph diagnostic agent"]
    G1 --> L
    G2 --> L
    G3 --> L
    J --> L
    L --> M["Diagnostic tools and evidence"]
    M --> N["LLM response generation"]
    N --> O["Dashboard / API"]
    O --> P["Findings, explanations and investigation checks"]
```

### Architecture components

  -----------------------------------------------------------------------
  Layer                   Responsibility          Candidate technologies
  ----------------------- ----------------------- -----------------------
  Data ingestion          Read CSV files and      Python, Pandas
                          metadata; extract       
                          scenario and fault      
                          information             

  Storage                 Preserve raw and        CSV, Parquet,
                          processed time-series   PostgreSQL
                          data                    

  Data quality            Validate schema,        Python, Pandera
                          timestamps, missing     
                          values, duplicates and  
                          plausible ranges        

  Canonical data model    Standardise equipment,  Python, SQL, Brick
                          sensors, units,         Schema
                          operating modes and     
                          fault metadata          

  Time-series processing  Align readings and      Pandas, NumPy, SciPy
                          create window-based     
                          features                

  Machine learning        Detect anomalies and    Scikit-learn, XGBoost
                          classify known faults   

  Explainability          Show which features     SHAP, feature analysis
                          influenced a result     

  Knowledge base          Index technical         LangChain, embeddings,
                          documents and retrieve  Qdrant or Chroma
                          relevant passages       

  Agent orchestration     Coordinate data/ML      LangGraph, OpenAI API
                          tools and knowledge     
                          retrieval               

  Backend and UI          Expose workflows and    FastAPI, Streamlit
                          present results         

  Testing and tracking    Test pipelines and      Pytest, MLflow
                          track experiments       
  -----------------------------------------------------------------------

Technology choices are provisional. Introduce components when the
project needs them rather than implementing the entire stack
immediately.

## Development roadmap

### Phase 1 --- Dataset discovery and understanding

-   Download the SD-AHU archive and inventory PDF.
-   Inspect the folder and CSV structure.
-   Identify sensor columns, units, timestamps and sampling frequency.
-   Understand time coverage, normal/faulted scenarios, fault types and
    severity labels.
-   Check how labels are encoded and profile missing values, duplicates
    and gaps.

**Deliverables:** exploration notebook, sensor dictionary, fault
catalogue, data profiling report and initial data-model proposal.

**Exit criterion:** Each file and its role are understood; relevant
sensor fields and labels are documented.

### Phase 2 --- Reusable data engineering pipeline

-   Implement configurable CSV ingestion.
-   Parse scenario, equipment, fault and severity metadata.
-   Validate schema, types, timestamps, sampling intervals and duplicate
    records.
-   Profile missing/invalid readings and standardise names or units
    where justified.
-   Preserve raw data and create processed Parquet or database tables.
-   Log validation issues and pipeline runs.

**Deliverables:** ingestion pipeline, validation framework, processed
dataset, metadata tables and data dictionary.

**Exit criterion:** The pipeline processes the initial dataset
consistently and reports data-quality issues.

### Phase 3 --- Time-series analytics and feature engineering

-   Explore sensor distributions and trends.
-   Compare fault-free and faulted periods.
-   Calculate rolling statistics and time-window features.
-   Derive engineering features such as temperature or pressure
    differentials only when the required measurements exist.
-   Examine sensor relationships and operating patterns.
-   Check feature stability and prevent future-data or label leakage.

**Deliverables:** feature pipeline, sensor trend analysis,
normal-operation analysis and model-ready features.

**Exit criterion:** Features have documented definitions and a
defensible relationship to equipment or fault behaviour.

### Phase 4 --- Machine-learning fault detection

Start with simple baselines and compare more advanced methods.

  Model / method           Intended use
  ------------------------ -----------------------------------
  Statistical thresholds   Transparent baseline
  Isolation Forest         Unsupervised anomaly detection
  Random Forest            Supervised fault classification
  XGBoost                  Tabular fault classification
  LSTM / temporal models   Sequential modelling if justified

Evaluate precision, recall, F1, confusion matrix by fault class,
false-positive and false-negative rates, performance by severity,
detection delay where possible, and generalisation to unseen
periods/scenarios.

Use time-aware train/test separation. Avoid random splitting of adjacent
time-series rows when it could leak similar operating conditions across
splits.

**Deliverables:** baseline detector, classifier where labels support it,
evaluation report and reproducible model artefacts.

**Exit criterion:** Performance is compared with suitable baselines and
errors/limitations are documented.

### Phase 5 --- Fault diagnosis and explainability

-   Identify sensor readings that changed from expected behaviour.
-   Surface features that contributed to predictions.
-   Use SHAP or other suitable explanation methods.
-   Relate model outputs to fault definitions and diagnostic rules.
-   Represent uncertainty and distinguish likely faults from confirmed
    faults.
-   Identify additional measurements or checks that may help an
    engineer.

**Deliverables:** diagnostic logic, evidence-generation module,
explainability output and example reports.

**Exit criterion:** An engineer can inspect the evidence behind a
flagged condition, not just a fault label.

### Phase 6 --- HVAC RAG knowledge system

Potential sources include LBNL inventories, dataset documentation,
equipment descriptions, fault descriptions, permitted manufacturer
manuals and technical diagnostic procedures.

Tasks: - Extract text and tables. - Use structure-aware chunking. -
Attach equipment, component and fault metadata. - Generate embeddings
and index documents. - Implement semantic or hybrid retrieval. - Add
reranking if evaluation shows value. - Return source references with
retrieved passages.

**Deliverables:** document ingestion pipeline, HVAC knowledge base,
retrieval workflow and evaluation examples.

**Exit criterion:** Relevant technical material can be retrieved with
identifiable sources. Retrieved material is not treated as proof that a
fault is present.

### Phase 7 --- LangGraph diagnostic agent

Potential controlled tools: - `get_equipment_status` -
`get_sensor_trends` - `detect_anomalies` - `classify_fault` -
`estimate_fault_severity` - `retrieve_technical_documentation` -
`generate_diagnostic_report`

Workflow: 1. Receive an engineer's question. 2. Identify equipment and
time period. 3. Retrieve relevant sensor data. 4. Run anomaly detection.
5. Run fault classification/diagnosis when appropriate. 6. Retrieve
technical documentation. 7. Combine analytical evidence and retrieved
knowledge. 8. Generate a structured response with uncertainty and
sources.

**Deliverables:** LangGraph workflow/state, controlled tool interfaces,
error handling, response format and agent evaluation cases.

**Exit criterion:** The agent coordinates tools reliably without
fabricating readings, results or diagnoses.

### Phase 8 --- Application development

Suggested features: - Equipment selection and health overview. -
Fault/anomaly alerts. - Sensor trend charts. - Fault classification and
severity. - Diagnostic evidence and uncertainty. - Technical knowledge
search. - Conversational diagnostic assistant. - Downloadable
investigation reports.

Use Streamlit for an initial interface and FastAPI for backend services
if appropriate.

**Deliverables:** engineer-facing application, backend endpoints and
example investigations.

**Exit criterion:** Users can investigate an issue without running
notebooks or manually calling model code.

### Phase 9 --- Multi-equipment expansion and evaluation

Suggested expansion order: 1. Chiller Plant. 2. Boiler Plant. 3. RTU. 4.
Dual-Duct AHU. 5. Fan-Powered VAV. 6. FCU.

For each dataset: - Inspect inventory and schema. - Map sensors and
units to the canonical model. - Document equipment-specific behaviour. -
Define supported fault labels and severity. - Reuse common ingestion and
validation components. - Develop equipment-specific features/models as
needed. - Evaluate independently before comparing equipment.

**Deliverables:** multi-equipment pipeline, equipment-specific feature
definitions, model catalogue, per-equipment evaluation and unified
diagnostic workflow.

**Exit criterion:** Multiple equipment types are supported without
assuming their sensors, fault labels or operating behaviour are
interchangeable.

## Example end-to-end diagnostic process

An engineer asks: **"Why is this AHU showing abnormal cooling
performance?"**

1.  **Question understanding:** identify equipment, investigation and
    time period.
2.  **Data retrieval:** fetch relevant AHU sensor readings.
3.  **Analytical investigation:** run anomaly detection and examine
    sensor trends.
4.  **Fault diagnosis:** evaluate likely fault categories using the
    appropriate classifier or diagnostic logic.
5.  **Knowledge retrieval:** find relevant technical fault descriptions
    and procedures.
6.  **Agent orchestration:** LangGraph coordinates tools and checks that
    evidence is available.
7.  **Response generation:** explain results and reference supporting
    evidence.
8.  **Engineer review:** present possible causes, uncertainty and
    suggested checks.

The output must distinguish observed sensor behaviour, model
predictions, supporting documentation, possible investigation steps and
what remains uncertain or requires engineering confirmation.

## Suggested repository structure

``` text
hvac-fault-intelligence/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── equipment/
│   └── pipeline/
├── data/
│   ├── raw/                 # Source data; normally not committed
│   ├── interim/
│   ├── processed/
│   └── external/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_quality.ipynb
│   ├── 03_time_series_analysis.ipynb
│   └── 04_feature_exploration.ipynb
├── src/
│   ├── ingestion/
│   ├── validation/
│   ├── data_model/
│   ├── preprocessing/
│   ├── features/
│   ├── analytics/
│   ├── models/
│   ├── diagnosis/
│   ├── explainability/
│   ├── rag/
│   ├── agents/
│   ├── api/
│   └── app/
├── knowledge_base/
│   ├── source_documents/
│   └── metadata/
├── models/
├── reports/
│   ├── data_quality/
│   ├── evaluation/
│   └── diagnostics/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── evaluation/
└── docs/
    ├── architecture/
    ├── data_dictionary/
    └── decisions/
```

## Initial technology stack

  Area                  Candidate technologies
  --------------------- ----------------------------------------------------
  Programming           Python
  Data processing       Pandas, NumPy
  Storage               Parquet; PostgreSQL if a queryable store is needed
  Data validation       Pandera
  Machine learning      Scikit-learn, XGBoost
  Explainability        SHAP
  RAG                   LangChain
  Vector database       Qdrant or Chroma
  Reranking             Cross-encoder
  Agent orchestration   LangGraph
  LLM                   OpenAI API
  Backend               FastAPI
  Frontend              Streamlit
  Testing               Pytest
  Experiment tracking   MLflow

## Immediate next steps

-   [ ] Download the [SD-AHU CSV
    archive](https://faultdetection.lbl.gov/dataset/simulated-sd-ahu/).
-   [ ] Download its inventory PDF from the same page.
-   [ ] Optionally download the Brick Schema TTL file.
-   [ ] Keep original files unchanged in a local raw-data directory.
-   [ ] Inspect the archive and inventory.
-   [ ] Produce a file inventory, sensor dictionary and fault catalogue.
-   [ ] Agree the canonical data model before implementing the full
    pipeline.

**Do not start with RAG, LangGraph or deep-learning models.** First
establish what the dataset contains, how its labels work and what the
measurements represent. Design later components around that verified
understanding.

## Project principles

1.  **Evidence before explanation:** diagnostic statements should be
    traceable to sensor data, model output or a cited technical source.
2.  **Equipment-aware design:** reuse infrastructure but preserve
    equipment-specific features, fault definitions and models.
3.  **Time-aware evaluation:** prevent data leakage and use appropriate
    temporal/scenario splits.
4.  **Human engineering oversight:** present likely faults and
    investigation guidance, not unsupported claims of confirmed
    mechanical failure.
5.  **Incremental delivery:** validate one equipment type end-to-end
    before expanding.
6.  **Reproducibility:** track source versions, transformations, model
    configurations and evaluation results.

## Project status

-   **Current stage:** Planning / dataset acquisition.
-   **Initial dataset:** Single-Duct Air Handling Unit (SD-AHU).
-   **Next milestone:** Dataset discovery and profiling.

Implementation details, model choices and the final data schema will be
confirmed after inspecting the downloaded LBNL files.
