# Contract Renewal & Risk Intelligence

**Purpose:** Extract renewal dates, notice periods, break clauses, price-review terms and contractual risk indicators; prioritise commercial review.

**Datasets / sources**
- [CUAD](https://www.atticusprojectai.org/cuad) – annotated commercial contracts for clause extraction.
- [CUAD on Hugging Face](https://huggingface.co/datasets/theatticusproject/cuad) – dataset access.
- [ContractNLI](https://stanfordnlp.github.io/contract-nli/) – evidence-grounded contract reasoning benchmark.
- [LEDGAR / LexGLUE](https://huggingface.co/datasets/lex_glue) – provision classification.
- [UK Contracts Finder](https://www.contractsfinder.service.gov.uk/) – public procurement and award context, not a complete signed-contract repository.
- [Faker](https://faker.readthedocs.io/) – generate synthetic supplier, contract-register and renewal-outcome records.

**Data model:** contracts, suppliers, owners, contract versions, extracted clauses, renewal events, notice deadlines, annual values, risk factors and review decisions. Public contract corpora do not reliably include actual renewal outcomes or internal ownership; create clearly labelled synthetic register records for these.

**Architecture**
```mermaid
flowchart TD
 A[PDF / DOCX / register] --> B[Ingestion and versioning]
 B --> C[OCR and layout-aware extraction]
 C --> D[Clause segmentation and extraction]
 D --> E[Structured contract store]
 D --> F[Embeddings and vector index]
 E --> G[Deterministic renewal-date rules]
 F --> H[Evidence retrieval and reranking]
 G --> I[Explainable risk prioritisation]
 H --> J[LLM answers with clause citations]
 I --> K[Dashboard and renewal workflow]
 J --> K
```

**Development process**
1. Define contract, supplier, owner, value, effective date, expiry date, notice period and renewal schema.
2. Download CUAD and ContractNLI; inspect formats, annotations and licence.
3. Create synthetic contract-register records and renewal outcomes; label synthetic data.
4. Parse PDFs/DOCX; OCR scans and retain page/paragraph coordinates.
5. Segment clauses and extract renewal, termination, notice, indexation and liability clauses into validated JSON.
6. Store every extracted value with source version, source text, page and confidence.
7. Calculate notice deadlines with deterministic, contract-specific rules; route ambiguous clauses to human review.
8. Build explainable risk factors: approaching notice deadline, high value, missing owner, auto-renewal, unusual clauses and missing documentation.
9. Add clause retrieval, reranking and cited question answering with abstention when evidence is absent.
10. Build renewal horizon filters, risk queue, owner assignment and export.
11. Evaluate date accuracy, clause precision/recall, retrieval recall@k, citation correctness and unsupported-answer rate.

**Example questions**
- Which contracts need a decision in the next 90/180 days?
- What is the last safe date to issue a non-renewal notice?
- Which high-value contracts have an approaching notice deadline?
- What renewal, break and price-review clauses apply?
- What evidence supports this contract's risk rating?
- Which contracts have missing owners or outdated signed versions?

**Controls / done:** Human legal/commercial approval; immutable document versions; role-based access; audit logs; prompt-injection protection. Done when users can inspect renewal dates, cited clauses, explainable risk and a reviewable action list.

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
