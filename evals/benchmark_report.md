# Benchmark Report: Agentic TOC-First vs. Naive Fixed-Chunk RAG (120-Page SEPA Manual)

## Summary Comparison (Averaged Across 3 Multi-Page Record Layouts)

| Metric | Naive Fixed-Chunk RAG | Agentic TOC-First + Hybrid RRF | Delta / Improvement |
| --- | ---: | ---: | ---: |
| **Pages Read (%)** | 100.0% (120/120) | 6.1% (7.3/120) | **-93.9 pp** |
| **Avg Tokens Processed** | 61,285 | 12,492 | **-79.6% tokens** |
| **Schema Validation Pass Rate (%)** | 0.0% | 100.0% | **+100.0 pp** |
| **Strict Field Extraction F1 (%)** | 25.5% | 100.0% | **+74.5 pp** |
| **Appendix Cross-Ref Resolution (%)** | 0.0% | 100.0% | **+100.0 pp** |

## Per-Record Breakdown

| Record Type | Pipeline | Pages Read | Tokens | Schema Valid | Precision | Recall | Strict F1 | Appendix Res. |
| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `SEPA-CT-01` | Naive RAG | 120/120 | 61,426 | FAIL | 50.0% | 19.4% | 28.0% | 0.0% |
| `SEPA-CT-01` | **Agentic TOC-First** | 8/120 | 12,009 | PASS | 100.0% | 100.0% | 100.0% | 100.0% |
| `SEPA-DD-02` | Naive RAG | 120/120 | 61,051 | FAIL | 35.7% | 15.6% | 21.7% | 0.0% |
| `SEPA-DD-02` | **Agentic TOC-First** | 7/120 | 13,279 | PASS | 100.0% | 100.0% | 100.0% | 100.0% |
| `ISO-CAMT-053` | Naive RAG | 120/120 | 61,379 | FAIL | 40.0% | 20.0% | 26.7% | 0.0% |
| `ISO-CAMT-053` | **Agentic TOC-First** | 7/120 | 12,187 | PASS | 100.0% | 100.0% | 100.0% | 100.0% |
