Translation: Les modèles d'apprentissage des machines exigent un profil prudent avant le déploiement.

Output Tokens: 15 | session.run() calls: 88

-------------------------------------------------------

Disk Size (.onnx+data): 316.75 MB

Model Load Time: 392.30 ms

Static Model RAM: 235.33 MB (Total RSS: 309.96 MB)

Peak Inference RAM: 309.96 MB (Delta: +0.00 MB)

-------------------------------------------------------

Latency Mean: 28984.05 ms

Latency P50 / P95: 25604.66 ms / 40674.70 ms

-> ONNX Runtime: 28841.64 ms (327.75 ms/call)

-> Python/NumPy: 142.41 ms

Throughput: 0.52 tokens/sec



Operator trace saved: en_fr_trace_2026-12-30_19-59-15_403.json (open in https://ui.perfetto.dev)





Translation (INT8): Les modèles d'apprentissage des machines exigent un profil prudent avant le déploiement.

Batched Beams: False | Output Tokens: 15 | session.run() calls: 47

-------------------------------------------------------

Disk Size (INT8): 80.66 MB

Model Load Time: 293.03 ms

Static Model RAM: 102.65 MB (Total RSS: 206.93 MB)

Peak Inference RAM: 212.41 MB

-------------------------------------------------------

Latency Mean: 491.66 ms

Latency P50 / P95: 492.35 ms / 500.68 ms

-> ONNX Runtime: 441.79 ms (9.40 ms/call)

Throughput: 30.51 tokens/sec