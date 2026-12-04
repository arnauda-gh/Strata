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
  `--pack pack-trunk40 --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --expert-profile expert-profile-coding.bin --expert-cache auto --ram-keep-gib 4 --vram-reserve-mib 32 --prefill 3072 --spec 2 --lookup-max-t 0 --max-context 262144 --kv int8 --kv-resident 20480 --host-core sibling --pool-cores 0,2,4,6,8,10,12,14 --aux-cpus auto --adapt-async 1 --prompt-cache 6 --conversation-cache-mib 4096 --mtp mtp-rt-q2_0 --mtp-draft-vocab terminal/data/draft_vocab_fr.bin --mtp-q4 all --prefill-head-alias --short-read 0`
- **Environment variables**:
  `STRATA_ENGINE_NICE=0`, `STRATA_PREFILL_CPU_SHARE_MAX=4096`, `STRATA_MTP_ROOM_MIN=8192`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_PCIE_FRAC=0`, Transparent Huge Pages (THP) enabled.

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

### Live Multi-Turn OpenCode Session (`/metrics`, up to `41,134` tokens)
- `16,152` tokens (`13,665` reused) -> **`68.0 tok/s`**
- `18,511` tokens (`16,374` reused) -> **`66.9 tok/s`**
- `19,968` tokens (`18,624` reused), `1,223` generated -> **`57.3 tok/s`** (`528/746` drafts accepted)
- `30,487` tokens (`28,682` reused) -> **`62.7 tok/s`**
- `38,850` tokens (`37,885` reused), `877` generated -> **`55.2 tok/s`**
- `41,134` tokens (`38,846` reused), `3,488` generated -> **`50.8 tok/s`** (`1,424/2,138` drafts accepted)
- **CPU Vision (`strata-vision`)**: `Red` on a 64×64 PNG in `857.6 ms` (`0 MiB` VRAM).
