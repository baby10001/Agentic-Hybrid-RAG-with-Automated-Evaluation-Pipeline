# Automated Evaluation Benchmark Report

- **Generated:** 2026-12-11 17:32:32 UTC
- **Mode:** `offline`
- **Dataset Size:** 15 Q&A pairs

## Summary Metrics

| Metric | Score |
| :--- | :--- |
| **Faithfulness** | 0.763 |
| **Context Precision** | 0.941 |
| **Answer Relevance** | 0.517 |
| **Route Accuracy** | 100.0% |
| **Refusal Accuracy** | 100.0% |
| **Citation Validity** | 100.0% |
| **Avg Latency** | 4.14 ms |

## Per-Question Breakdown

| ID | Route (Exp/Act) | Refusal (Exp/Act) | Citations | Faithfulness | Context Prec | Answer Rel | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `q01` | vector_search / vector_search | False / False | PASS | 0.778 | 0.875 | 0.875 | 7.61 |
| `q02` | vector_search / vector_search | False / False | PASS | 0.778 | 1.000 | 0.091 | 5.39 |
| `q03` | vector_search / vector_search | False / False | PASS | 0.829 | 1.000 | 0.200 | 5.24 |
| `q04` | vector_search / vector_search | False / False | PASS | 0.771 | 0.846 | 0.615 | 4.76 |
| `q05` | vector_search / vector_search | False / False | PASS | 0.806 | 0.900 | 0.300 | 5.07 |
| `q06` | vector_search / vector_search | False / False | PASS | 0.806 | 1.000 | 0.167 | 4.83 |
| `q07` | vector_search / vector_search | False / False | PASS | 0.806 | 0.875 | 0.375 | 4.59 |
| `q08` | vector_search / vector_search | False / False | PASS | 0.771 | 0.933 | 0.667 | 4.87 |
| `q09` | vector_search / vector_search | False / False | PASS | 0.765 | 0.800 | 0.200 | 4.96 |
| `q10` | vector_search / vector_search | False / False | PASS | 0.760 | 0.889 | 0.167 | 4.61 |
| `q11` | direct_answer / direct_answer | False / False | PASS | 0.263 | 1.000 | 0.556 | 1.13 |
| `q12` | direct_answer / direct_answer | False / False | PASS | 0.316 | 1.000 | 0.545 | 1.20 |
| `q13` | out_of_scope / out_of_scope | True / True | PASS | 1.000 | 1.000 | 1.000 | 1.14 |
| `q14` | out_of_scope / out_of_scope | True / True | PASS | 1.000 | 1.000 | 1.000 | 1.10 |
| `q15` | vector_search / vector_search | True / True | PASS | 1.000 | 1.000 | 1.000 | 5.62 |
