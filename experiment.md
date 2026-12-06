## 1. Adding a 6th node to a 5-node ring (2000 docs x 3 copies, 5 different rings per row)

| vnodes | copies moved (mean) | fraction moved: mean | min | max | ideal |
|---:|---:|---:|---:|---:|---:|
| 1 | 996 | 0.166 | 0.085 | 0.255 | 0.167 |
| 16 | 1011 | 0.168 | 0.142 | 0.194 | 0.167 |
| 128 | 999 | 0.167 | 0.149 | 0.180 | 0.167 |

## 2. Balance: documents (copies) per node on the 5-node ring (ideal = 1200 per node)

| vnodes | counts, ring 0 | max/mean (avg of 5 rings) | min/mean | std/mean |
|---:|:---|---:|---:|---:|
| 1 | [1242, 705, 777, 1862, 1414] | 1.45 | 0.47 | 0.413 |
| 16 | [1273, 1107, 1181, 1351, 1088] | 1.15 | 0.83 | 0.115 |
| 128 | [1179, 1158, 1284, 1188, 1191] | 1.05 | 0.95 | 0.036 |

## 3. Exact node search vs one HNSWIndex per node (2000 docs, dim 32, k=10, 100 queries)

| method | recall@10 | distances per query | vs exact |
|:---|---:|---:|---:|
| exact on every node | 1.000 | 6000 | 1.00x |
| HNSW per node, ef=10 | 0.968 | 1134 | 0.19x |
| HNSW per node, ef=50 | 1.000 | 2958 | 0.49x |

(index build time for the 5 node indexes: 4.7 s)