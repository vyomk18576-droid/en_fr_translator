import os
import gc
import time
import psutil
import argparse
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
from huggingface_hub import hf_hub_download


def get_ram_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def translate_and_time(text, session, tokenizer, beam_width=3, max_len=128):
    t_total_start = time.perf_counter()

    source_ids = tokenizer.encode(text, out_type=int, add_bos=True, add_eos=True)
    src_input = np.array([source_ids], dtype=np.int64)

    beams = [(0.0, [tokenizer.bos_id()])]
    completed_beams = []

    ort_time_sec = 0.0
    ort_calls = 0

    for _ in range(max_len):
        new_beams = []
        for score, seq in beams:
            if seq[-1] == tokenizer.eos_id():
                completed_beams.append((score, seq))
                continue

            tgt_input = np.array([seq], dtype=np.int64)

            t_ort = time.perf_counter()
            logits = session.run(
                ["logits"], {"source_ids": src_input, "target_ids": tgt_input}
            )[0]
            ort_time_sec += time.perf_counter() - t_ort
            ort_calls += 1

            probs = softmax(logits[0, -1, :])
            log_probs = np.log(probs + 1e-10)
            top_k_indices = np.argsort(log_probs)[-beam_width:]

            for token_idx in top_k_indices:
                new_beams.append((score + log_probs[token_idx], seq + [int(token_idx)]))

        if not new_beams:
            break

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
        "python_overhead_ms": (total_time_sec - ort_time_sec) * 1000,
        "ort_calls": ort_calls,
    }


def main():
    parser = argparse.ArgumentParser(description="Profile EN-FR ONNX Transformer")
    parser.add_argument("--text", type=str, default="The quick brown fox jumps over the lazy dog.")
    parser.add_argument("--beam_width", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    repo_id = "abxy12344/en_fr_translator"
    tokenizer_path = hf_hub_download(repo_id=repo_id, filename="shared_tokenizer.model")
    onnx_data_path = hf_hub_download(repo_id=repo_id, filename="transformer_translation.onnx.data")
    onnx_path = hf_hub_download(repo_id=repo_id, filename="transformer_translation.onnx")

    disk_mb = (os.path.getsize(onnx_path) + os.path.getsize(onnx_data_path)) / (1024 ** 2)

    # --- 1. Baseline & Model Load Memory ---
    gc.collect()
    ram_baseline = get_ram_mb()

    tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)

    t0 = time.perf_counter()
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000

    ram_after_load = get_ram_mb()

    # --- 2. Warmup ---
    for _ in range(args.warmup):
        translate_and_time(args.text, session, tokenizer, beam_width=args.beam_width)

    # --- 3. Benchmark Pass (No profiler overhead) ---
    results = []
    peak_ram = ram_after_load

    for _ in range(args.runs):
        res = translate_and_time(args.text, session, tokenizer, beam_width=args.beam_width)
        results.append(res)
        peak_ram = max(peak_ram, get_ram_mb())

    totals = np.array([r["total_ms"] for r in results])
    ort_times = np.array([r["ort_ms"] for r in results])
    py_times = np.array([r["python_overhead_ms"] for r in results])
    tokens = results[0]["num_tokens"]
    calls = results[0]["ort_calls"]

    print(f"\nTranslation:          {results[0]['translation']}")
    print(f"Output Tokens:        {tokens} | session.run() calls: {calls}")
    print("-" * 55)
    print(f"Disk Size (.onnx+data): {disk_mb:.2f} MB")
    print(f"Model Load Time:        {load_ms:.2f} ms")
    print(f"Static Model RAM:       {ram_after_load - ram_baseline:.2f} MB (Total RSS: {ram_after_load:.2f} MB)")
    print(f"Peak Inference RAM:     {peak_ram:.2f} MB (Delta: +{peak_ram - ram_after_load:.2f} MB)")
    print("-" * 55)
    print(f"Latency Mean:           {totals.mean():.2f} ms")
    print(f"Latency P50 / P95:      {np.percentile(totals, 50):.2f} ms / {np.percentile(totals, 95):.2f} ms")
    print(f"  -> ONNX Runtime:      {ort_times.mean():.2f} ms ({ort_times.mean() / calls:.2f} ms/call)")
    print(f"  -> Python/NumPy:      {py_times.mean():.2f} ms")
    print(f"Throughput:             {(tokens / (totals.mean() / 1000)):.2f} tokens/sec")

    # --- 4. Separate Operator-Level Trace (1 run) ---
    prof_opts = ort.SessionOptions()
    prof_opts.enable_profiling = True
    prof_opts.profile_file_prefix = "en_fr_trace"
    prof_session = ort.InferenceSession(
        onnx_path, sess_options=prof_opts, providers=["CPUExecutionProvider"]
    )
    translate_and_time(args.text, prof_session, tokenizer, beam_width=args.beam_width)
    trace_file = prof_session.end_profiling()
    print(f"\nOperator trace saved:   {trace_file} (open in https://ui.perfetto.dev)")


if __name__ == "__main__":
    main()