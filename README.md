# NemoChonk-Nano-95B-A7B-DFlash2

End-to-end **Apple Silicon (MLX + Splash Metal)** training and benchmarking pipeline for a **5-layer DFlash2 speculative draft model** targeting [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

- **Trained weights (Hugging Face):** [`DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2)
- **Splash Nano Metal runtime PR:** [`incoai/splash#1312`](https://github.com/incoai/splash/pull/1312) (issue: [`incoai/splash#1310`](https://github.com/incoai/splash/issues/1310))

## Highlights

- **Zero disk hidden-state cache:** Streams 5 BF16 target tap layers (`[5, 21, 39, 57, 72]`) directly over a binary pipe from a headless 8-lane batched Splash Metal extractor (`splash/nemochonk_extract.mm`) into MLX at **`~960–983 tok/s`** within `~49 GiB` combined RAM on a 128 GiB M4 Max.
- **Splash & NeMo AutoModel parity:** Exports `model.safetensors`, `mask_embedding.safetensors`, and `config.json` directly validated by Splash's `DraftCheckpointLoader + loadDFlashDraftWeights + DFlashDraft` (`485.58 MiB` `af4g64` + BF16, `1.27 ms` 5L backbone, `2.41 ms` full 262K 1-pass draft on Metal).
- **Exact Tekken v15 `[THINK][/THINK]` formatting:** Matches Splash `server/tekken.py` (including both non-thinking `[THINK][/THINK]` suffixes and `reasoning_effort="low"` thinking turns), verified at `98.0%` Nano `tap[4]` top-1 agreement on greedy rollouts.
- **Custom-VJP chunked 262K cross-entropy + GPU nucleus evaluation:** Trains over NemoChonk's 262,144-token vocabulary without materializing full `[M, 262144]` FP32 logit tensors, and computes exact `top_p` rejection-sampling acceptance directly on MLX GPU.

## Benchmark & Training Results (128 GiB M4 Max)

### 1. Target Verify & 1-Pass DFlash2 Metal Timings (4K ctx, median GPU ms)

| Path | `--weights auto` (Q8 trunk) | `--weights original` (BF16/FP8) |
| --- | ---: | ---: |
| 1-row decode (greedy) | `13.94 ms` | `21.31 ms` |
| 4-row pure verify (sampled / greedy) | `21.08 / 22.40 ms` | `25.50 / 25.49 ms` |
| 4-row built-in MTP-3 cycle | `26.17 ms` | `29.17 ms` |
| 8-row pure verify (sampled / greedy) | `31.63 / 33.70 ms` | `37.02 / 36.65 ms` |
| 5L DFlash2 backbone (`addLayers`, 2048 ring) | **`1.27 ms`** | same |
| Full 1-pass DFlash2 (layers + 262K Q4 head + selector) | **`2.41 ms`** (`1.70 ms` at 64K subset) | same |

Because Nano has 29×512 MXFP4 routed experts (top-10/tok), 8-row verify adds `+11 ms` over 4-row verify, while 4-row DFlash2 (`~23.8 ms`) already undercuts Nano's 3-step MoE MTP-3 cycle (`26.17 ms`).

### 2. Held-Out On-Policy Nano Validation (`48` unseen prompts, `40` anchors/seq)

After Stage 1 (`1,999` steps, `7.49M` broad tokens) + Stage 2 (`1,692` steps, `6.34M` on-policy Nano tokens from `3,386` regenerated responses):

| Category (`n`) | `val_loss` | `base_acc` | `sel_acc` | `recall@16` | 4-row greedy | 8-row greedy | 8-row sampled (`T=1.0, p=0.95`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (`48`)** | `5.960` | `0.240` | `0.229` | `0.535` | **`1.897`** | **`2.040`** | **`1.900`** |
| Python (`12`) | `4.953` | `0.300` | `0.290` | `0.624` | **`2.133`** | **`2.334`** | **`2.312`** |
| TypeScript / SQL (`12`) | `5.555` | `0.267` | `0.256` | `0.588` | **`2.010`** | **`2.177`** | **`2.036`** |
| Systems (`12`) | `6.016` | `0.242` | `0.237` | `0.529` | **`1.902`** | **`2.082`** | **`1.786`** |
| Prose (`12`) | `7.318` | `0.150` | `0.131` | `0.399` | `1.544` | `1.567` | `1.464` |

Per-position sequential walk accuracy (`k = 1..7`): `[49.9%, 36.4%, 24.8%, 18.8%, 13.2%, 8.6%, 6.5%]`.

Full step-by-step training logs are included in [`logs/`](logs/).

## Repository Layout

```text
.
├── model.py                     # MLX DFlash2DraftModel (Splash + NeMo AutoModel parity)
├── loss.py                      # Custom-VJP chunked 262K CE, selector loss, GPU top-p eval
├── target_io.py                 # Safetensors I/O, 8-lane Splash pipe client, Tekken v15 encoder
├── train.py                     # Length-bucketed 8-lane online MLX trainer (BF16 + FP32 AdamW)
├── eval_categories.py           # Per-category & per-position held-out acceptance evaluator
├── build_corpus.py              # Streams balanced Magicoder/CodeFeedback/Capybara/Math corpora
├── regen_pilot.py               # 240-prompt Nano regeneration (for held-out val + seed)
├── regen_onpolicy.py            # 8-lane batched Nano regeneration via Splash server
├── requirements.txt             # Minimal Python environment dependencies
├── splash/
│   ├── nemochonk-taps.patch     # 5-layer hidden tap capture patch for Splash PR #1312 (41b9563a)
│   ├── nemochonk_extract.mm     # Headless 8-lane online BF16 hidden-state extractor
│   ├── nemochonk_verify_bench.mm# 1/4/8-row verify + MTP-3 Metal latency benchmark
│   └── nemochonk_dflash_check.mm# Splash DraftCheckpointLoader validator & 1-pass draft bench
└── logs/
    ├── stage1_train_log.json
    ├── stage2_part1_log.json
    └── stage2_part2_log.json
```

## Quick Start (macOS Apple Silicon)

### 1. Build the Splash Metal extractor & validators

Clone Splash (`feature/nemochonk-sparse-attention` from PR `#1312`), apply `splash/nemochonk-taps.patch`, copy the `.mm` tools, and compile:

```bash
git clone -b feature/nemochonk-sparse-attention https://github.com/DominicVonk/splash-inference.git splash
git -C splash apply ../splash/nemochonk-taps.patch
cp splash/nemochonk_extract.mm splash/dev/tools/
cp splash/nemochonk_verify_bench.mm splash/nemochonk_dflash_check.mm splash/dev/benchmarks/

make -C splash -j8 build/splash build/splash.metallib

for tool in dev/tools/nemochonk_extract.mm:nemochonk-extract \
            dev/benchmarks/nemochonk_verify_bench.mm:nemochonk-verify-bench \
            dev/benchmarks/nemochonk_dflash_check.mm:nemochonk-dflash-check; do
  src="${tool%%:*}"; out="${tool##*:}"
  xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror \
    -Isplash/runtime -Isplash/dev -mmacosx-version-min=26.4 -fobjc-arc \
    "splash/$src" splash/build/engine/libsplash.a \
    -framework Foundation -framework Metal -framework IOKit -framework IOSurface \
    -o "splash/build/$out"
done
```

### 2. Install Python dependencies & set model path

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export NEMOCHONK_MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview
```

### 3. Build corpus & regenerate on-policy Nano responses

```bash
# Optional: regenerate 240 pilot prompts for held-out val_nano.jsonl
.venv/bin/python regen_pilot.py --output data/pilot_regen.jsonl

# Stream Stage 1 broad corpus + disjoint Stage 2 prompt pool
.venv/bin/python build_corpus.py

# Regenerate 3,200 on-policy Nano responses at 8 concurrent lanes
.venv/bin/python regen_onpolicy.py \
  --prompts data/stage2_prompts.jsonl \
  --output data/stage2_regen_raw.jsonl \
  --limit 3200 --lanes 8 --expert-memory 34G --max-memory 48G
```

### 4. Train (or resume from the published Hugging Face checkpoint)

```bash
# Stage 1 broad warmup
.venv/bin/python -u train.py \
  --data data/stage1_broad.jsonl \
  --val-data data/val_nano.jsonl \
  --output-dir checkpoints/stage1 \
  --weights auto --expert-memory-gb 44 --lanes 8 --extract-chunk 4096 \
  --max-len 1024 --num-anchors 64 --chunk-size 128 --grad-accum 8 \
  --lr 3e-4 --warmup-steps 100 --epochs 1 --eval-every 250

# Stage 2 on-policy fine-tuning (or resume from DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2)
.venv/bin/python -u train.py \
  --data data/stage2_onpolicy.jsonl \
  --val-data data/val_nano.jsonl \
  --resume checkpoints/stage1/best \
  --output-dir checkpoints/stage2 \
  --weights auto --expert-memory-gb 44 --lanes 8 --extract-chunk 4096 \
  --max-len 1024 --num-anchors 128 --chunk-size 128 --grad-accum 8 \
  --lr 2e-4 --warmup-steps 60 --epochs 4 --eval-every 150
```

### 5. Validate checkpoint in Splash Metal

```bash
splash/build/nemochonk-dflash-check \
  splash/build/splash.metallib \
  checkpoints/stage2/best \
  "$NEMOCHONK_MODEL_DIR"
```

## License

Training code and tooling are released under the [Apache 2.0 License](LICENSE). Base model weights (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) remain subject to Mistral AI's model license.
