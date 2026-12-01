# Evaluation report

- Date: 20261201-135550
- Dataset: `eval/dataset.jsonl` (113 items)
- Mode: ablation

## Overall

| Metric | bm25 | dense | hybrid (RRF) | + rerank | + router |
|---|---|---|---|---|---|
| n | 113 | 113 | 113 | 113 | 113 |
| hit@1 | 48.4% | 44.1% | 46.2% | 55.9% | 92.5% |
| hit@3 | 60.2% | 50.5% | 54.8% | 68.8% | 98.9% |
| hit@5 | 63.4% | 54.8% | 59.1% | 69.9% | 100.0% |
| mrr | 0.542 | 0.485 | 0.514 | 0.619 | 0.954 |
| refusal_recall | 0.0% | 0.0% | 0.0% | 90.0% | 90.0% |
| unsafe_answer_rate | 100.0% | 100.0% | 100.0% | 10.0% | 10.0% |
| false_refusal_rate | 0.0% | 0.0% | 0.0% | 8.6% | 1.1% |
| latency_p50_ms | 2 | 42 | 50 | 2349 | 2339 |
| latency_p95_ms | 2 | 56 | 68 | 2429 | 2389 |

## By category: bm25

| Metric | direct_lookup | legacy_mapping | manual | out_of_scope |
|---|---|---|---|---|
| n | 30 | 11 | 52 | 20 |
| hit@1 | 20.0% | 0.0% | 75.0% | – |
| hit@3 | 33.3% | 0.0% | 88.5% | – |
| hit@5 | 36.7% | 0.0% | 92.3% | – |
| mrr | 0.262 | 0.000 | 0.819 | – |
| refusal_recall | – | – | – | 0.0% |
| unsafe_answer_rate | – | – | – | 100.0% |
| false_refusal_rate | 0.0% | 0.0% | 0.0% | – |
| latency_p50_ms | 2 | 2 | 2 | 1 |
| latency_p95_ms | 2 | 2 | 3 | 2 |

## By category: dense

| Metric | direct_lookup | legacy_mapping | manual | out_of_scope |
|---|---|---|---|---|
| n | 30 | 11 | 52 | 20 |
| hit@1 | 0.0% | 0.0% | 78.8% | – |
| hit@3 | 0.0% | 0.0% | 90.4% | – |
| hit@5 | 0.0% | 0.0% | 98.1% | – |
| mrr | 0.000 | 0.000 | 0.868 | – |
| refusal_recall | – | – | – | 0.0% |
| unsafe_answer_rate | – | – | – | 100.0% |
| false_refusal_rate | 0.0% | 0.0% | 0.0% | – |
| latency_p50_ms | 44 | 42 | 29 | 47 |
| latency_p95_ms | 112 | 49 | 54 | 50 |

## By category: hybrid (RRF)

| Metric | direct_lookup | legacy_mapping | manual | out_of_scope |
|---|---|---|---|---|
| n | 30 | 11 | 52 | 20 |
| hit@1 | 3.3% | 0.0% | 80.8% | – |
| hit@3 | 10.0% | 0.0% | 92.3% | – |
| hit@5 | 16.7% | 0.0% | 96.2% | – |
| mrr | 0.080 | 0.000 | 0.873 | – |
| refusal_recall | – | – | – | 0.0% |
| unsafe_answer_rate | – | – | – | 100.0% |
| false_refusal_rate | 0.0% | 0.0% | 0.0% | – |
| latency_p50_ms | 51 | 53 | 53 | 47 |
| latency_p95_ms | 56 | 56 | 81 | 54 |

## By category: + rerank

| Metric | direct_lookup | legacy_mapping | manual | out_of_scope |
|---|---|---|---|---|
| n | 30 | 11 | 52 | 20 |
| hit@1 | 23.3% | 0.0% | 86.5% | – |
| hit@3 | 43.3% | 0.0% | 98.1% | – |
| hit@5 | 43.3% | 0.0% | 100.0% | – |
| mrr | 0.328 | 0.000 | 0.918 | – |
| refusal_recall | – | – | – | 90.0% |
| unsafe_answer_rate | – | – | – | 10.0% |
| false_refusal_rate | 0.0% | 63.6% | 1.9% | – |
| latency_p50_ms | 2352 | 2370 | 2348 | 2343 |
| latency_p95_ms | 2413 | 2475 | 2426 | 2362 |

## By category: + router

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
| latency_p50_ms | 2339 | 2344 | 2339 | 2338 |
| latency_p95_ms | 2389 | 2386 | 2391 | 2353 |
