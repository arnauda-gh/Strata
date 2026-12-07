# Optimizations — `arnauda-gh/Strata` Fork (Ryzen 7 5800H + RTX 3060 Laptop 6 GB)

This document summarizes every source-code patch, compiler configuration, speculative drafter optimization, and runtime tuning applied in this fork. All changes are tailored specifically to run **`Qwen4-35B-A3B-UD-IQ4_XS` at 256k context (`262,144` tokens) with 0% target-model intelligence loss** on the hardware described in [README.md](README.md).

---

## 1. Exact Target Hardware & Software Profile

| Component | Measured Specification |
|---|---|
| **CPU** | AMD Ryzen 7 5800H (`znver3`, 8 physical cores / 16 SMT threads, AVX2 / FMA / F16C / BMI2, **no AVX-512**, L1d 256 KiB ×8, L2 4 MiB ×8, L3 16 MiB, NUMA node 0) |
| **RAM** | 30.7 GiB usable DDR4 (`32,174,852 KiB`), ~28–32 GB/s measured AVX2 CPU expert pool throughput |
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU (`sm_86`, 6,144 MiB total / **5,825 MiB** usable CUDA VRAM, 115–125 W power limit) |
| **PCIe Link** | PCIe Gen 3 x8 active (Gen 3 x16 capable) — measured **6.7 GB/s** H2D bandwidth |
| **Driver & OS** | NVIDIA Driver `620.70.06` (CUDA UMD 13.5), Fedora Linux 44 (`Linux 7.3.4-200.fc44.x86_64`) |
| **Build Toolchain** | CUDA `nvcc` `V12.9.41`, `x86_64-conda-linux-gnu-g++` `14.4.0`, CMake `4.2.3`, Ninja |
| **Target Model** | `Qwen4-35B-A3B-UD-IQ4_XS` (40-layer trunk `19 GiB` + `10.73 GiB` NVMe streaming Engram/PLE) — **target weights 100% untouched** |

---

## 2. Bottleneck Analysis on This Machine

1. **Limited VRAM (`5,825 MiB`) vs `10,240` routed `(layer, expert)` pairs**:
   - Only a subset of hot experts fits on the GPU (`~607–1,120` slots).
   - The previous full-vocabulary `IQ4_NL` MTP drafter (`432 MiB` experts + `397 MiB` head/logits) forced the prefill chunk down from `2048` to `1024` tokens (`822.6 tok/s` on 5k prefill).
2. **`--prefill-head-alias` VRAM accounting bug**:
   - Before the fix, `native_head.unload()` zeroed `native_head.weight_bytes()` *before* `expert cache auto` sized the cache, omitting **`417,177,600` bytes (~397.9 MiB)** from the VRAM reservation. During decode, the output head spilled to pinned host memory over the `6.7 GB/s` PCIe link, collapsing decode throughput to **~19.8 tok/s**.
   - Additionally, `o.prefill_chunk` was overwritten by the non-alias borrow clamp before `--prefill-head-alias` selected its chunk, preventing `2048`- and `3072`-token prefill chunks.
3. **Laptop PCIe (`6.7 GB/s`) vs Zen 3 DDR4 (`~32 GB/s`)**:
   - During decode, PCIe miss streaming (`pcie_frac`) adds latency compared to all 8 physical AVX2 cores; pinning all 8 physical cores (`0,2,4,6,8,10,12,14`) with `STRATA_PCIE_FRAC=0` and `STRATA_ADAPT_NOWAIT=1` maximizes throughput.
   - During prefill, increasing chunks from `2048` to **`3072` tokens** cuts full-model streaming passes on ~5.5k prompts from 3 down to 2, provided `STRATA_PREFILL_CPU_SHARE_MAX=4096` keeps CPU+GPU hybrid sharing enabled at `3072` tokens.

---

## 3. Source Code Modifications

All C++/CUDA edits below are **bit-exact** or **100% lossless on the target model** (every speculative draft token is strictly verified by the untouched `UD-IQ4_XS` target weights).

### 3.1. CUDA `q4_lite` Q8 HC-Down `RPW=2` (from PR `#7817`)
- [engine/include/strata/kernels/hc_q8_fast_mode.hpp](engine/include/strata/kernels/hc_q8_fast_mode.hpp) *(new header)*
- [engine/src/kernels/cuda/fused_gr.cu](engine/src/kernels/cuda/fused_gr.cu) (`launch_q8_fast_down`, `launch_q8_t`)
- **Effect**: Uses `RPW=2` rows per CUDA block on `q4_lite` CUDA (`gr_down_q8_fast_kernel<T, 2, true>`) instead of `4` to expose higher warp occupancy for `sm_86`.

### 3.2. Zen 3 AVX2 `IQ4_XS` Parallel Decode (`znver3`)
- [engine/src/kernels/cpu/iq_avx2.cpp](engine/src/kernels/cpu/iq_avx2.cpp) (`Fmt32<23>::decode`)
- [engine/src/quant/x86/dot_avx2.cpp](engine/src/quant/x86/dot_avx2.cpp) (`iq4_xs_lanes`)
- [engine/src/kernels/cpu/iq_avx2_rows.inl](engine/src/kernels/cpu/iq_avx2_rows.inl) (`row_dot`)
- **Effect**:
  - Replaces sequential `vpshufb(kvalues_iq4nl)` + two dependent `_mm256_sign_epi8` operations with two independent parallel lookups (`kvalues_iq4nl_abs` and `kvalues_iq4nl_sgn`) — **100% bit-identical**.
  - Uses `A = 2` integer accumulators in `row_dot` for `NT <= 3` to break the 8-deep serial `vpaddd` dependency chain on Zen 3 — **bit-identical integer sum**.

### 3.3. `--prefill-head-alias` VRAM Reservation Fix & `3072` Chunk Unlock
- [engine/src/program/generate.cpp](engine/src/program/generate.cpp)
- **Effect**:
  - Captures `prefill_head_alias_bytes = native_head.weight_bytes()` before `native_head.unload()` and adds `head_alias_reserve` to both `reserve` and `post_cache_extra_b` (`head_host_spill: false`).
  - Saves `asked_prefill_chunk` before non-alias clamping, extends `candidates[]` with `3072`, and lowers the head-alias headroom guard from `512 MiB` to `128 MiB` (while retaining automatic chunk step-down on allocation fallback).

### 3.4. Lightweight Lossless `Q2_0` MTP Drafter (`0%` Target Quality Loss)
- [terminal/tools/qwen4_mtp_rt.py](terminal/tools/qwen4_mtp_rt.py)
- **Effect**: Adds `--experts q2_0` (`Q2_0_ID = 42`, via `MTP_PACK.q2_0`) to pack only the 256 routed experts of the speculative draft block `blk.40` from **`432 MiB` (`IQ4_NL`) down to `216 MiB` (`Q2_0`)**. This frees **+135 hot VRAM expert slots** for the untouched `UD-IQ4_XS` trunk while sustaining **~80.3% draft acceptance**.

### 3.5. MTP `--mtp-q4 all` Buffer Compaction (`+62.5 MiB` VRAM)
- [engine/src/core/mtp.cpp](engine/src/core/mtp.cpp) (`MtpDrafter::load`, `MtpDrafter::make_q4_head`)
- **Effect**: When `--mtp-q4 all` quantizes the MTP dense projections and pruned draft head to `Q4_0`, compacts `dense_` (`61.0 → 25.3 MiB`) and reallocates `dhead_` (`74.0 → 50.8 MiB`) to drop superseded `q8_0`/original buffers, freeing **~62.5 MiB VRAM** (~40 additional hot trunk expert slots).

### 3.6. Layer-Major `R` in VRAM (`borrow_slack` + `R`/`R_hi` Split), Vectorized Scatter & QSA Optimizations
- [engine/src/prefill/prefill.cpp](engine/src/prefill/prefill.cpp), [engine/src/prefill/kernels.cu](engine/src/prefill/kernels.cu), [engine/src/program/generate.cpp](engine/src/program/generate.cpp)
- **Effect**:
  - Exposes the unused tail of the borrowed `xcache` region (`borrow_slack`) to `lm_prepare()`, and splits `LmBufs::R` across `borrow_slack` (`R`) and `cudaMalloc` (`R_hi`) on chunk boundaries so 50/50 slack/free fragmentation never wastes VRAM. Together with `first = 1` lending for long Layer-Major prompts, super-chunks reach **`23,040` tokens** with `R` resident in VRAM (`r_dev = true`), cutting 69k PCIe traffic from `193.6 GB` down to **`47.1 GB` (4.1× less)**.
  - Vectorizes `moe_scatter_add_kernel` with `float4` loads/stores when `N % 4 == 0`.
  - Skips redundant `kv_stage_from_host` copies across sub-chunks of the same QSA layer in `lm_run`, and wires `STRATA_SELECT_TWO_PASS=1` into `lm_run`.

### 3.7. Native Fused Int8 `Q4_K` Down Kernel (`40/40` Layers) & `all_own_fused()` Compaction
- [engine/src/prefill/moe_fused_iq.cu](engine/src/prefill/moe_fused_iq.cu), [engine/src/prefill/prefill.cpp](engine/src/prefill/prefill.cpp)
- **Effect**:
  - Adds CUDA `sm_80+` `T_Q4_K` down projection support behind `T_IQ4_XS` gate/up when `D_ROWS_K % 256 == 0` (`n_ff = 512`), writing per-32-value code sums into spare bytes `72–79` of `H` in the `IQ4_XS` gate/up epilogue and enabling `cp.async` 16-byte weight staging (`sw_on`) + 6-word register-lean loads (`KLEAN`) for `Q4_K` down. Moves all **40/40 layers** off the slow FP16 dequant+cuBLAS fallback onto fused int8 tensor cores (`~2×` faster MoE compute).
  - Adds `all_own_fused()` in `prefill.cpp` to omit unused FP16/MMQ scratch (`Xs`, `Hh`, `Hq`, `dq_gu`/`dq_d`, `lb.mixed_h`) and shrink `GU`/`H`/`Xq` to fused sizes when every layer runs on `experts_native`, reclaiming `~220 MiB` of VRAM for larger super-chunks.

### 3.8. Lazy `STRATA_LM_HEAD_ALIAS` for Long Layer-Major Prompts
- [engine/src/program/generate.cpp](engine/src/program/generate.cpp) (`lend`, `refill`)
- **Effect**: Keeps `native_head` resident and `--short-read 64` enabled on short/medium prompts (`< 12,288` tokens, avoiding the ~450 ms reload penalty on multi-turn deltas), and temporarily unloads `native_head` only during long Layer-Major prompts (`≥ 12,288` tokens), restoring it in `~101 ms` inside `refill()` (re-dropping verify graphs only if the device pointer moves).

---

## 4. Target-Specific Build Flags (`sm_86` + `q4_lite` + `znver3`)

```bash
cmake -S engine -B build-q4lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_QUANT_AVX2_EXTRA="-march=znver3;-mtune=znver3"
cmake --build build-q4lite --target strata -j8

# CPU Vision encoder (0 MiB VRAM overhead)
cmake -S engine/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j8
```

---

## 5. Optimal Runtime Configuration (256k Context)

- **Engine flags**:
  `--pack pack-trunk40 --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --expert-profile expert-profile-coding.bin --expert-cache auto --ram-keep-gib 4 --vram-reserve-mib 32 --prefill 1536 --spec 2 --lookup-max-t 0 --max-context 262144 --kv int8 --kv-resident 20480 --host-core sibling --pool-cores 0,2,4,6,8,10,12,14 --aux-cpus auto --adapt-async 1 --prompt-cache 6 --conversation-cache-mib 4096 --mtp mtp-rt-q2_0 --mtp-draft-vocab terminal/data/draft_vocab_fr.bin --mtp-q4 all --short-read 64`
- **Environment variables**:
  `STRATA_ENGINE_NICE=0`, `STRATA_PREFILL_CPU_SHARE_MAX=4096`, `STRATA_MTP_ROOM_MIN=8192`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_PCIE_FRAC=0`, `STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_PREFILL_LM_TOKENS=32768`, `STRATA_PREFILL_LM_MARGIN_MIB=32`, `STRATA_LM_HEAD_ALIAS=1`, `STRATA_PF_HC_REGION=1`, `STRATA_EMB_REUSE_ACCOUNT=1`, `STRATA_SELECT_TWO_PASS=1`, Transparent Huge Pages (THP) enabled.

---

## 6. Measured Results (AC Power, `Qwen4-35B-A3B-UD-IQ4_XS`)

### Controlled Ablation Progression (`5.5k` Code Prompt + `20.3k` Needle-in-a-Haystack)

| Configuration | Context & KV | Prefill 5.5k | Decode 5.5k | Thinking Decode | Prefill 20.3k | Decode 20.3k | Total 5.5k+256 | Tool + 20k Needle |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp b12974` (`-ub 512`, MTP off) | 128k `q8_0` | 250.1 tok/s (`22.3 s`) | 33.7 tok/s | — | 356.6 tok/s (`57.1 s`) | 29.7 tok/s | — | Pass |
| Initial Strata PR `#7774` | 256k `int8` | 1,143.8 tok/s (`4.87 s`) | 50.2 tok/s | — | 1,443.7 tok/s (`14.10 s`) | 62.2 tok/s | ~10.0 s | Pass |
| `O1_zen3_rpw2_sys` (`znver3` + `RPW=2` + coding profile, no MTP) | 256k `int8` | 1,147.9 tok/s (`4.85 s`) | 52.3 tok/s | 52.3 tok/s | 1,460.9 tok/s (`13.94 s`) | **74.6 tok/s** | 9.76 s | Pass |
| `O3_mtp_spec2` (full-vocab `IQ4_NL` MTP, chunk stepped to 1024) | 256k `int8` | 822.6 tok/s (`6.77 s`) | 56.8 tok/s | 56.1 tok/s | 1,051.6 tok/s (`19.36 s`) | 58.3 tok/s | 11.29 s | Pass |
| `R3_mtp_alias` (pre-fix `--prefill-head-alias`: host head spill) | 256k `int8` | 944.6 tok/s (`5.90 s`) | 19.8 tok/s | 21.9 tok/s | 1,366.8 tok/s (`14.89 s`) | 23.3 tok/s | 18.84 s | Pass |
| `B6_nomtp_hw_tuned` (`AVX2` + `k8v4` + `nowait` + 8c, no MTP) | 256k `k8v4` | 1,058.8 tok/s (`5.26 s`) | 56.6 tok/s | 61.9 tok/s | 1,300.6 tok/s (`15.65 s`) | 66.1 tok/s | 9.80 s | Pass |
| `L1_mtp_q2_fr_spec2_int8` (`Q2_0` MTP, `alias 2048`, `room 512`) | 256k `int8` | 965.1 tok/s (`5.77 s`) | **70.4 tok/s** | **72.4 tok/s** | 1,384.6 tok/s (`14.70 s`) | 64.4 tok/s | 9.42 s | Pass |
| **`P1_N4_uncoupled_pcie0_res32` (Merged on `main`: `Q2_0` MTP + `alias 3072` + `CPU_SHARE_MAX=4096`)** | **256k `int8`** | **1,224.9 tok/s (`4.55 s`)** | **70.2 tok/s** | **71.3 tok/s** | **1,552.0 tok/s (`13.12 s`)** | **59.3 tok/s** | **8.20 s** | **Pass (100%)** |

### Prefill Optimization Campaign (256k `int8`, `--kv-resident 20480`, Cold 9.4k / Delta ~558 / 34.8k / 69.0k)

| Stage / Configuration | Cold 9.4k | Multi-Turn Delta (~558 tok) | Cold 34.8k (Needle) | Cold 69.0k (Needle) | Decode (MTP) | Needles |
|---|---:|---:|---:|---:|---:|---|
| Baseline (`P1_N4`, `alias 3072`, FP16 MoE) | 1,095.7 tok/s (`8.55 s`) | 1.743 s | 1,313.3 tok/s (`26.52 s`) | 1,296.3 tok/s (`53.24 s`) | 58.6–61.9 tok/s | Pass / Pass |
| `B7_no_alias_3072` (MTP compaction) | 1,122.3 tok/s (`8.35 s`) | **1.232 s** | 1,280.5 tok/s (`27.20 s`) | 1,292.9 tok/s (`53.38 s`) | 57.8–66.3 tok/s | Pass / Pass |
| `B5_alias_lm_2048` (LM `R` in VRAM + `float4` scatter) | 1,365.8 tok/s (`6.86 s`) | 1.844 s | 1,513.9 tok/s (`23.00 s`) | 1,602.4 tok/s (`43.07 s`) | 57.4–66.3 tok/s | Pass / Pass |
| `B6_alias_lm_2048` (+ fused `Q4_K` down 40/40) | 1,401.9 tok/s (`6.68 s`) | 1.727 s | 1,588.9 tok/s (`21.92 s`) | 1,703.9 tok/s (`40.50 s`) | 60.7–70.8 tok/s | Pass / Pass |
| `B6c_alias_lm_1536` (+ `Q4_K` staging/`KLEAN` + `all_own_fused` + `R`/`R_hi`) | 1,392.5 tok/s (`6.73 s`) | 1.721 s | 1,757.2 tok/s (`19.82 s`) | 1,856.4 tok/s (`37.18 s`) | 57.5–65.2 tok/s | Pass / Pass |
| **`B6d_prod_1536` (Merged: `--prefill 1536 --short-read 64` + `STRATA_LM_HEAD_ALIAS=1`)** | **1,435.5 tok/s (`6.53 s`, +31.0%)** | **1.282 s (-26.4%)** | **1,766.9 tok/s (`19.71 s`, +34.5%)** | **1,871.8 tok/s (`36.87 s`, +44.4%)** | **61.1–66.3 tok/s** | **Pass / Pass** |

### Live Multi-Turn OpenCode Session (`/metrics`, up to `41,134` tokens)
- `16,152` tokens (`13,665` reused) -> **`68.0 tok/s`**
- `18,511` tokens (`16,374` reused) -> **`66.9 tok/s`**
- `19,968` tokens (`18,624` reused), `1,223` generated -> **`57.3 tok/s`** (`528/746` drafts accepted)
- `30,487` tokens (`28,682` reused) -> **`62.7 tok/s`**
- `38,850` tokens (`37,885` reused), `877` generated -> **`55.2 tok/s`**
- `41,134` tokens (`38,846` reused), `3,488` generated -> **`50.8 tok/s`** (`1,424/2,138` drafts accepted)
- **CPU Vision (`strata-vision`)**: `Red` on a 64×64 PNG in `857.6 ms` (`0 MiB` VRAM).

---

## 7. Reproducing the Exact Setup (Model Download, Conversion & Launch)

All commands below assume you cloned this fork into `Strata/` and are running inside it.

### 7.1. Download the Exact Model Files (`unsloth/Qwen4-35B-A3B-GGUF`)

Download the three exact GGUF artifacts (~30.7 GiB total; ~33 GB on disk including converted pack/MTP):

```bash
mkdir -p models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS

# Using aria2c (fast multi-connection download, resumable)
aria2c -c -x 8 -s 8 -k 8M \
  -d models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS \
  -o Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

aria2c -c -x 8 -s 8 -k 8M \
  -d models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS \
  -o Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"

aria2c -c -x 8 -s 8 -k 8M \
  -d models/Qwen4-35B-A3B-GGUF \
  -o mmproj-BF16.gguf \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf"
```

*(Fallback with `curl`: replace each `aria2c ...` with `curl -L -C - -o <dest> <url>`.)*

Exact verified file sizes:
- `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`: `20,516,282,464` bytes (40-layer trunk + in-file `blk.40` MTP layer)
- `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`: `11,520,258,240` bytes (Engram / PLE table)
- `mmproj-BF16.gguf`: `902,822,144` bytes (Vision projector)

### 7.2. Create the Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy regex jinja2 pyyaml tqdm requests pillow psutil
```

### 7.3. Split Trunk, Pack Runtime Files & Build the `Q2_0` MTP Drafter

```bash
mkdir -p models/Strata-Qwen4-IQ4_XS

# 1. Extract the 40-layer trunk (splits merged GGUF tensors, drops blk.40 MTP & PLE ref)
python terminal/tools/qwen4_split_gguf.py \
  --gguf models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out models/Strata-Qwen4-IQ4_XS/qwen4-35b-a3b-trunk40.gguf

# 2. Pack native GGUF index + BF16-compatible dense tensors + tokenizer
python terminal/tools/iq_pack.py \
  --gguf models/Strata-Qwen4-IQ4_XS/qwen4-35b-a3b-trunk40.gguf \
  --compat-bf16 \
  --out models/Strata-Qwen4-IQ4_XS/pack-trunk40

# 3. Pack the lossless Q2_0 MTP draft layer from blk.40 (216 MiB experts + 65 MiB dense)
python terminal/tools/qwen4_mtp_rt.py \
  --gguf models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out models/Strata-Qwen4-IQ4_XS/mtp-rt-q2_0 \
  --experts q2_0

# 4. Build an expert-cache placement profile (40 layers x 256 experts = 10,240 pairs)
python terminal/tools/make_profile.py \
  --no-base --n-layer 40 --n-expert 256 \
  --out models/Strata-Qwen4-IQ4_XS/expert-profile.bin
```

*(Optional coding optimization: record a representative trace with `build-q4lite/strata --dump-routing coding-routing.bin ...` on your coding corpus and pass `coding-routing.bin --reorder` to `make_profile.py` to generate an `expert-profile-coding.bin`.)*

### 7.4. Launch the OpenAI/Anthropic-Compatible Server on `127.0.0.1:8080`

Create `strata-serve.json` (adjust absolute paths if placed elsewhere):

```json
{
  "exe": "./build-q4lite/strata",
  "model_name": "qwen4-35b-a3b",
  "tokenizer": "./models/Strata-Qwen4-IQ4_XS/pack-trunk40/tokenizer",
  "host": "127.0.0.1",
  "gpu": [0],
  "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
  "vision": {
    "exe": "./build-vision/bin/strata-vision",
    "mmproj": "./models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf",
    "model": "./models/Strata-Qwen4-IQ4_XS/qwen4-35b-a3b-trunk40.gguf",
    "threads": 8
  },
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "STRATA_ENGINE_NICE": "0",
    "STRATA_MTP_ROOM_MIN": "2048",
    "STRATA_POOL_SPIN_US": "500",
    "STRATA_ADAPT_NOWAIT": "1",
    "STRATA_PREFILL_CPU_SHARE_MAX": "4096",
    "STRATA_PCIE_FRAC": "0",
    "STRATA_PREFILL_LAYER_MAJOR": "1",
    "STRATA_PREFILL_LM_TOKENS": "32768",
    "STRATA_PREFILL_LM_MARGIN_MIB": "32",
    "STRATA_LM_HEAD_ALIAS": "1",
    "STRATA_PF_HC_REGION": "1",
    "STRATA_EMB_REUSE_ACCOUNT": "1",
    "STRATA_SELECT_TWO_PASS": "1"
  },
  "args": [
    "--pack", "./models/Strata-Qwen4-IQ4_XS/pack-trunk40",
    "--native", "./models/Strata-Qwen4-IQ4_XS/qwen4-35b-a3b-trunk40.gguf",
    "--native-dense-gguf", "./models/Strata-Qwen4-IQ4_XS/qwen4-35b-a3b-trunk40.gguf",
    "--ple-gguf", "./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "--expert-profile", "./models/Strata-Qwen4-IQ4_XS/expert-profile.bin",
    "--expert-cache", "auto",
    "--ram-keep-gib", "4",
    "--vram-reserve-mib", "32",
    "--prefill", "1536",
    "--spec", "2",
    "--lookup-max-t", "0",
    "--max-context", "262144",
    "--kv", "int8",
    "--kv-resident", "20480",
    "--host-core", "sibling",
    "--pool-cores", "0,2,4,6,8,10,12,14",
    "--aux-cpus", "auto",
    "--adapt-async", "1",
    "--prompt-cache", "6",
    "--conversation-cache-mib", "4096",
    "--mtp", "./models/Strata-Qwen4-IQ4_XS/mtp-rt-q2_0",
    "--mtp-draft-vocab", "./terminal/data/draft_vocab_fr.bin",
    "--mtp-q4", "all",
    "--short-read", "64"
  ]
}
```

Start the server and open `http://127.0.0.1:8080/` (built-in **Monitor** dashboard) or point OpenCode/any OpenAI client at `http://127.0.0.1:8080/v1`:

```bash
PYTHONPATH=terminal .venv/bin/python terminal/serve/server.py \
  --engine strata \
  --config strata-serve.json \
  --host 127.0.0.1 \
  --port 8080 \
  --no-api-key
```

---

## 8. Potential Further Lossless Optimizations

On `Qwen4-35B-A3B-UD-IQ4_XS`, both long-context prefill (97.4% pure GPU compute utilization on 69k tokens, only 2.6% PCIe wait) and cold-expert decode are now very close to the physical hardware ceiling of an RTX 3060 Laptop (30 SMs, 6 GB VRAM) + Ryzen 7 5800H (~32 GB/s DDR4). Two modest incremental avenues remain:

1. **Adaptive / multi-session expert routing profile**: Building `expert-profile-coding.bin` from real multi-turn OpenCode sessions (instead of a single synthetic trace) can lift the GPU VRAM expert hit rate from ~52% toward ~56–60%.
2. **`--kv k8v4` on >32k sessions**: Quantizing V to 4-bit (while keeping K at exact `INT8`) reduces QSA attention bandwidth and adds ~30 extra VRAM expert slots at very long contexts, at a small trade-off in 5.5k prefill throughput (`-160 tok/s`).

---

## 9. Phase 2 Lossless Engine Optimizations (`qwen4-35b-a3b` on `sm_86` + `znver3`)

After Phase 1 runtime tuning (`--kv-resident 8192`, `--pcie-frac 0`, `--ple-row-cache 2097152`, `STRATA_KQ256=1`, `STRATA_IO_THREADS=32`, `STRATA_GDN_SPLIT=1`, `STRATA_GR_V3=1`, and `-march=znver3 -mtune=znver3` `strata-vision`), four custom C++/CUDA/Python optimization stages were implemented and ablated with 0% target-weight approximation:

1. **Stage 2A — VRAM Compaction (`868 -> 1,442` expert slots, `2.29 GiB` VRAM)**:
   - Skipped duplicate CPU RoPE table materialization on trunk layers, consolidated dense layer weights into a 256B-aligned single slab, chunked `--mtp-q4 all` upload (`mtp.cpp`), lowered `kLateAllocMib` to `96` MiB (`auto_cache.hpp`), and stopped dedicating PCIe share arenas when `--pcie-frac 0`.
   - *Trade-off*: No quality loss; +490 extra GPU expert slots (`+0.78 GiB`), improving `p5k` (`1,426.4 -> 1,501.7 tok/s`), `delta` (`1,117.9 -> 1,023.3 ms`), and decode (`72.1 -> 74.5 tok/s`).
2. **Stage 2B — Prefill & Layer-Major Scratch Aliasing (`p20k` `1,913.4 tok/s`)**:
   - Freed live `sx[2][2]` registers in `moe_fused_iq.cu` (`Q4_K` down), tuned `fused_tile_rule.hpp` (`ww=4` for `< 40` SMs), aliased GDN TC scratch onto dead `m.qkv` (`gdn_tc_scratch_on()`) and unlocked split TC GDN for 30 SMs (`std::max(1, HV / 2)`), added sub-chunk FP16 dense caching inside existing `64 MiB` `GEMM_SCRATCH`, omitted `lb.mixed` when `skip_lb_mixed` holds, loaned idle `ring_room_base_` in `lm_run`, and partitioned `uniq` resident-first with corrected `off[]` offsets.
   - *Trade-off*: Eliminates `49 MiB` permanent GDN scratch allocation while keeping strict 32 MiB VRAM safety margin.
3. **Stage 2C — Lossless `q4_opt` Kernel Ports & Zen 3 AVX2 Fixes (`80.2 tok/s` decode)**:
   - Enabled `STRATA_Q4_OPT=1` (`q4_opt.hpp` / `strata_geometry.cmake`) and ported `a389331b9` + `dcfc17bfa` (`STRATA_QFUSE=1`, `STRATA_SMALL_UNR=3`) while **rejecting** `STRATA_Q8_INPLACE=1` (upstream +6% KL regression).
   - Fixed Zen 3 store-to-load forwarding (STLF) stalls in `iq4_xs_lanes` (`dot_avx2.cpp`) via XMM register shifts + `_mm256_broadcastw_epi16`, and upgraded `q8k_quant_avx2` (`iq_avx2.cpp`) to 4-way unrolled `_mm256_sad_epu8` + `_mm_prefetch`.
   - *Trade-off*: Zero target-model drift; `+5.2 tok/s` decode on `p5k` (`75.0 -> 80.2 tok/s`) and `delta` (`74.3 -> 79.6 tok/s`).
4. **Stage 2D — `sm_86-real` / PLE `Direct` Fix / CLOCK Cache / O(N) Server Capture & Runtime Knobs (`84.1 tok/s` decode)**:
   - Configured CMake with `-DSTRATA_Q6K_EXPERTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86-real`; upgraded `PleTable::RowCache` (`ple_reader.cpp`) from round-robin to 1-bit CLOCK eviction; implemented missing `PleIo::Direct` path in `PleTable::gather_raw_iq4nl` (`ngram.cpp`, activating `STRATA_PLE_COMPACT=1` DMA savings -> `p20k` peak **`1,921.9 tok/s`**); replaced O(N²) `+=` string accumulation in `terminal/serve/server.py` with O(1) list appends.
   - **Final runtime knobs (`arm9b`)**: `STRATA_POOL_SPIN_US=500` (replaces 20 ms idle worker busy-spin, avoiding 45 W laptop CPU/GPU thermal/boost contention -> **`84.1 tok/s` decode** on `p5k`, **`76.9 tok/s`** on `p20k`) and `STRATA_MTP_ROOM_MIN=2048` (activates layer-major ring borrowing down to `2,048` new tokens -> `3.344 s` on `p21k_stream`). **Rejected** `STRATA_TOPK_ACTIVE_ANY=1` due to `delta` (`73.1 -> 66.6 tok/s`) and `p5k` (`84.1 -> 81.8 tok/s`) regressions.


