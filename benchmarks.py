import os
import gc
import time
import psutil
import argparse
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import quantize_dynamic, QuantType


def get_ram_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def log_softmax(x):
    x_max = np.max(x, axis=-1, keepdims=True)
    lse = x_max + np.log(np.sum(np.exp(x - x_max), axis=-1, keepdims=True))
    return x - lse


def translate_fast(text, session, tokenizer, beam_width=3, max_len=128, batch_beams=False):
    t_total_start = time.perf_counter()

    source_ids = tokenizer.encode(text, out_type=int, add_bos=True, add_eos=True)
    src_input = np.array([source_ids], dtype=np.int64)

    beams = [(0.0, [tokenizer.bos_id()])]
    completed_beams = []
    ort_time_sec = 0.0
    ort_calls = 0

    for _ in range(max_len):
        active_beams = []
        for score, seq in beams:
            if seq[-1] == tokenizer.eos_id():
                completed_beams.append((score, seq))
            else:
                active_beams.append((score, seq))

        # Early stop once we have enough completed beams
        if not active_beams or len(completed_beams) >= beam_width:
            break

        new_beams = []
        if batch_beams and len(active_beams) > 1:
            # All active beams have the exact same sequence length at this step
            src_batch = np.repeat(src_input, len(active_beams), axis=0)
            tgt_batch = np.array([seq for _, seq in active_beams], dtype=np.int64)

            t_ort = time.perf_counter()
            logits = session.run(
                ["logits"], {"source_ids": src_batch, "target_ids": tgt_batch}
            )[0]
            ort_time_sec += time.perf_counter() - t_ort
            ort_calls += 1

            log_probs_batch = log_softmax(logits[:, -1, :])
            for i, (score, seq) in enumerate(active_beams):
                top_k = np.argsort(log_probs_batch[i])[-beam_width:]
                for tok in top_k:
                    new_beams.append((score + log_probs_batch[i, tok], seq + [int(tok)]))
        else:
            for score, seq in active_beams:
                tgt_input = np.array([seq], dtype=np.int64)
                t_ort = time.perf_counter()
                logits = session.run(
                    ["logits"], {"source_ids": src_input, "target_ids": tgt_input}
                )[0]
                ort_time_sec += time.perf_counter() - t_ort
                ort_calls += 1

                log_probs = log_softmax(logits[0, -1, :])
                top_k = np.argsort(log_probs)[-beam_width:]
                for tok in top_k:
                    new_beams.append((score + log_probs[tok], seq + [int(tok)]))

        beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]

    best_seq = max(completed_beams + beams, key=lambda x: x[0])[1]
    if tokenizer.eos_id() in best_seq:
        best_seq = best_seq[: best_seq.index(tokenizer.eos_id())]

    output_tokens = best_seq[1:]
    translation = tokenizer.decode(output_tokens)
    total_time_sec = time.perf_counter() - t_total_start

    return {
        "translation": translation,
        "num_tokens": len(output_tokens),
        "total_ms": total_time_sec * 1000,
        "ort_ms": ort_time_sec * 1000,
        "ort_calls": ort_calls,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default="Machine learning models require careful profiling before deployment.")
    parser.add_argument("--beam_width", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--quant_out", type=str, default="transformer_translation_int8.onnx")
    args = parser.parse_args()

    repo_id = "abxy12344/en_fr_translator"
    tokenizer_path = hf_hub_download(repo_id=repo_id, filename="shared_tokenizer.model")
    hf_hub_download(repo_id=repo_id, filename="transformer_translation.onnx.data")
    fp32_path = hf_hub_download(repo_id=repo_id, filename="transformer_translation.onnx")

    # --- 1. Dynamic INT8 Quantization (runs once) ---
    if not os.path.exists(args.quant_out):
        print(f"Quantizing FP32 model -> {args.quant_out} ...")
        quantize_dynamic(
            model_input=fp32_path,
            model_output=args.quant_out,
            weight_type=QuantType.QUInt8,
        )

    disk_mb = os.path.getsize(args.quant_out) / (1024 ** 2)

    # --- 2. Load INT8 Model & Measure Static RAM ---
    gc.collect()
    ram_baseline = get_ram_mb()

    tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)
    t0 = time.perf_counter()
    session = ort.InferenceSession(args.quant_out, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000
    ram_after_load = get_ram_mb()

    # Check if dynamic batching is supported by the exported graph
    batch_beams = True
    try:
        translate_fast(args.text, session, tokenizer, beam_width=args.beam_width, batch_beams=True)
    except Exception:
        batch_beams = False
        print("Note: ONNX graph has fixed batch_size=1; falling back to unbatched beams.")
        translate_fast(args.text, session, tokenizer, beam_width=args.beam_width, batch_beams=False)

    # --- 3. Benchmark ---
    results = []
    peak_ram = ram_after_load
    for _ in range(args.runs):
        res = translate_fast(args.text, session, tokenizer, beam_width=args.beam_width, batch_beams=batch_beams)
        results.append(res)
        peak_ram = max(peak_ram, get_ram_mb())

    totals = np.array([r["total_ms"] for r in results])
    ort_times = np.array([r["ort_ms"] for r in results])
    tokens = results[0]["num_tokens"]
    calls = results[0]["ort_calls"]

    print(f"\nTranslation (INT8):   {results[0]['translation']}")
    print(f"Batched Beams:        {batch_beams} | Output Tokens: {tokens} | session.run() calls: {calls}")
    print("-" * 55)
    print(f"Disk Size (INT8):     {disk_mb:.2f} MB  (was 316.75 MB)")
    print(f"Model Load Time:      {load_ms:.2f} ms")
    print(f"Static Model RAM:     {ram_after_load - ram_baseline:.2f} MB (Total RSS: {ram_after_load:.2f} MB)")
    print(f"Peak Inference RAM:   {peak_ram:.2f} MB")
    print("-" * 55)
    print(f"Latency Mean:         {totals.mean():.2f} ms  (was 33881.68 ms)")
    print(f"Latency P50 / P95:    {np.percentile(totals, 50):.2f} ms / {np.percentile(totals, 95):.2f} ms")
    print(f"  -> ONNX Runtime:    {ort_times.mean():.2f} ms ({ort_times.mean() / calls:.2f} ms/call)")
    print(f"Throughput:           {(tokens / (totals.mean() / 1000)):.2f} tokens/sec  (was 0.44 tokens/sec)")


if __name__ == "__main__":
    main()