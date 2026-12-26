# Invoice & Purchase Order Intelligence

**Purpose:** Extract invoice and PO data, match invoices to purchase orders and goods receipts, detect discrepancies and route exceptions to reviewers.

**Datasets / sources**
- [CORD](https://github.com/clovaai/cord) – annotated receipt images; useful document-AI practice, not a full invoice/PO dataset.
- [SROIE](https://rrc.cvc.uab.es/?ch=13) – receipt OCR and key-information extraction.
- [FUNSD](https://guillaumejaume.github.io/FUNSD/) – form understanding and entity relations.
- [RVL-CDIP](https://www.cs.cmu.edu/~aharley/rvl-cdip/) – document image classification.
- [Hugging Face document datasets](https://huggingface.co/datasets?task_categories=task_categories:document-question-answering) – discover further document QA datasets.
- [Faker](https://faker.readthedocs.io/) – synthetic supplier, PO, invoice and goods-received records.

These benchmarks develop OCR/layout skills but do not provide a complete invoice–PO–receipt matching corpus. Generate linked synthetic transactions with known match and mismatch labels.

**Architecture**
```mermaid
flowchart TD
 A[Invoice / PO / receipt] --> B[Upload and document classification]
 B --> C[OCR and layout extraction]
 C --> D[Header and line-item extraction]
 D --> E[Validation and normalisation]
 E --> F[Supplier and PO master data]
 F --> G[Two-way / three-way matching]
 G --> H[Duplicate and discrepancy rules]
 H --> I[Exception queue]
 I --> J[Human review and approval]
 G --> K[AP dashboard and audit store]
 J --> K
```

**Development process**
1. Define canonical invoice, PO, supplier and goods-received schemas.
2. Download the document datasets and record licence/usage limits.
3. Generate synthetic linked PO/invoice/receipt records, including partial receipts, credit notes and deliberate mismatches.
4. Build secure file ingestion, document classification and OCR.
5. Extract header and line-item fields with confidence and page coordinates.
6. Normalise supplier names, dates, currencies, tax and units.
7. Match invoice to PO using exact IDs first, then controlled fuzzy matching.
8. Implement two-way and three-way matching with configurable tolerances.
9. Detect duplicate invoices using identifiers and document similarity.
10. Build reviewer UI showing source document, extracted fields, matching result and exception reason.
11. Evaluate field extraction, line-item accuracy, match precision/recall and duplicate detection.
12. Add audit, access, retention and sensitive-data controls.

**Example questions**
- Which invoices have no matching PO?
- Which line items exceed PO price or quantity?
- Are there duplicate or near-duplicate invoices?
- Which invoices are nearing payment due dates?
- Which suppliers have the highest exception rate?
- Show the differences between invoice, PO and receipt.
- What value is currently blocked by exceptions?

**Controls / done:** Prototype must not autonomously approve or pay invoices. Protect bank and personal data. Done when a reviewer can inspect extracted fields, match results and exception evidence with an audit trail.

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
