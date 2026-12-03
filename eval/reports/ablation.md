# Evaluation report

- Date: 20261203-050638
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
| refusal_recall | 0.0% | 0.0% | 0.0% | 95.0% | 95.0% |
| unsafe_answer_rate | 100.0% | 100.0% | 100.0% | 5.0% | 5.0% |
| false_refusal_rate | 0.0% | 0.0% | 0.0% | 11.8% | 1.1% |
| latency_p50_ms | 1 | 36 | 42 | 1875 | 1868 |
| latency_p95_ms | 2 | 56 | 60 | 1920 | 1891 |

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
| latency_p50_ms | 1 | 2 | 1 | 1 |
| latency_p95_ms | 2 | 2 | 2 | 1 |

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
| latency_p50_ms | 24 | 30 | 45 | 24 |
| latency_p95_ms | 85 | 48 | 56 | 37 |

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
| latency_p50_ms | 44 | 42 | 42 | 39 |
| latency_p95_ms | 60 | 54 | 52 | 48 |

## By category: + rerank

| Metric | direct_lookup | legacy_mapping | manual | out_of_scope |
|---|---|---|---|---|
| n | 30 | 11 | 52 | 20 |
| hit@1 | 23.3% | 0.0% | 86.5% | – |
| hit@3 | 43.3% | 0.0% | 98.1% | – |
| hit@5 | 43.3% | 0.0% | 100.0% | – |
| mrr | 0.328 | 0.000 | 0.918 | – |
| refusal_recall | – | – | – | 95.0% |
| unsafe_answer_rate | – | – | – | 5.0% |
| false_refusal_rate | 0.0% | 90.9% | 1.9% | – |
| latency_p50_ms | 1874 | 1879 | 1875 | 1882 |
| latency_p95_ms | 1901 | 1929 | 1898 | 1923 |

## By category: + router

| Metric | direct_lookup | legacy_mapping | manual | out_of_scope |
|---|---|---|---|---|
| n | 30 | 11 | 52 | 20 |
| hit@1 | 100.0% | 100.0% | 86.5% | – |
| hit@3 | 100.0% | 100.0% | 98.1% | – |
| hit@5 | 100.0% | 100.0% | 100.0% | – |
| mrr | 1.000 | 1.000 | 0.918 | – |
| refusal_recall | – | – | – | 95.0% |
| unsafe_answer_rate | – | – | – | 5.0% |
| false_refusal_rate | 0.0% | 0.0% | 1.9% | – |
| latency_p50_ms | 1874 | 1864 | 1867 | 1863 |
| latency_p95_ms | 1888 | 1903 | 1890 | 1888 |
