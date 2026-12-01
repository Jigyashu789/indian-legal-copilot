# Evaluation report

- Date: 20261201-134647
- Dataset: `eval/dataset.jsonl` (113 items)
- Mode: retrieval

## Overall

| Metric | copilot (retrieval) |
|---|---|
| n | 113 |
| hit@1 | 92.5% |
| hit@3 | 98.9% |
| hit@5 | 100.0% |
| mrr | 0.954 |
| refusal_recall | 90.0% |
| unsafe_answer_rate | 10.0% |
| false_refusal_rate | 1.1% |
| latency_p50_ms | 2410 |
| latency_p95_ms | 2465 |

## By category: copilot (retrieval)

| Metric | direct_lookup | legacy_mapping | manual | out_of_scope |
|---|---|---|---|---|
| n | 30 | 11 | 52 | 20 |
| hit@1 | 100.0% | 100.0% | 86.5% | – |
| hit@3 | 100.0% | 100.0% | 98.1% | – |
| hit@5 | 100.0% | 100.0% | 100.0% | – |
| mrr | 1.000 | 1.000 | 0.918 | – |
| refusal_recall | – | – | – | 90.0% |
| unsafe_answer_rate | – | – | – | 10.0% |
| false_refusal_rate | 0.0% | 0.0% | 1.9% | – |
| latency_p50_ms | 2405 | 2403 | 2413 | 2421 |
| latency_p95_ms | 2438 | 2450 | 2459 | 2468 |
