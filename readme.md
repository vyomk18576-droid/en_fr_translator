# English-to-French Translator

A custom English-to-French machine translation model built from scratch using a PyTorch Transformer architecture. The model has been exported to ONNX for highly optimized, lightweight local inference.
Trained using google colab on A100 gpu 

It achieves a BLEU score of **~26**, demonstrating strong structural understanding of cross-lingual semantics.

## Architecture & Hosting
* **Architecture:** Sequence-to-Sequence Transformer with Flash Attention and vocabulary sharing.
* **Format:** ONNX (Open Neural Network Exchange).
* **Weights:** Model weights (~330 MB) and the custom SentencePiece tokenizer are hosted externally on Hugging Face at [`abxy12344/en_fr_translator`](https://huggingface.co/abxy12344/en_fr_translator). 

*Note: You do not need to download the weights manually. The inference script will automatically fetch and cache them directly from Hugging Face on the first run.*

## Quickstart

**1. Clone the repository**
```bash
git clone [https://github.com/vyomk18576-droid/en_fr_translator.git]
cd en_fr_translator 
```

**2. Install the dependencies**
```bash
pip install -r requirements.txt
```

**3. Run inference**
```bash
python inference.py --text "Hello, how are you?"
```

## CPU Profiling & Quantization

Benchmarked over 10 runs on Windows CPU (`ONNX Runtime CPUExecutionProvider`, `beam_width=3`, Python 3.12) using `"Machine learning models require careful profiling before deployment."` (15 output tokens, identical translation across FP32 and INT8):

| Metric | FP32 Baseline (`benchmarks.py`) | INT8 + Early Stop (`quantize_and_benchmark.py`) | Change |
| :--- | :---: | :---: | :---: |
| Disk Size | 316.75 MB | 80.66 MB | 3.93x smaller |
| Model Load Time | 392.30 ms | 293.03 ms | 1.34x faster |
| Static / Peak RAM (RSS) | 235.33 / 309.96 MB | 102.65 / 212.41 MB | -31.5% peak RAM |
| `session.run()` Calls | 88 | 47 | 1.87x fewer (early stop) |
| ORT Time / Call | 327.75 ms | 9.40 ms | 34.9x faster (dynamic INT8) |
| Latency (Mean / P50 / P95) | 28,984 / 25,605 / 40,675 ms | 492 / 492 / 501 ms | 59x mean / 81x P95 |
| Throughput | 0.52 tok/s | 30.51 tok/s | ~59x higher |

Full profiling results are available in **benchmarks.md** file above

## Roadmap
- [x] Export PyTorch Transformer to ONNX format.
- [x] Host model weights on Hugging Face and build local inference pipeline.
- [X] Upload the original Google Colab training source code and dataset preparation scripts.
