# Optimisations — Fork `arnauda-gh/Strata` (Ryzen 7 5800H + RTX 3060 Laptop 6 Go)

Ce document récapitule l'intégralité des modifications de code source, paramètres de compilation, outillage MTP et réglages runtime appliqués sur ce fork **spécialement conçu pour exécuter `Qwen4-35B-A3B-UD-IQ4_XS` en contexte 256k (`262 144` tokens) avec 0 % de perte d'intelligence** sur la machine cible décrite dans [README.md](README.md).

---

## 1. Profil matériel & logiciel cible exact

| Composant | Spécification exacte mesurée |
|---|---|
| **CPU** | AMD Ryzen 7 5800H (`znver3`, 8 cœurs physiques / 16 threads SMT, AVX2 / FMA / F16C / BMI2, **sans AVX-512**, L1d 256 KiB ×8, L2 4 MiB ×8, L3 16 MiB, NUMA node 0) |
| **RAM** | 30,7 GiB DDR4 utilisables (`32 174 852 KiB`), bande passante pool mesurée ~28–32 GB/s sur AVX2 |
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU (`sm_86`, 6 144 MiB total / **5 825 MiB** utilisables sous CUDA, power limit 115–125 W) |
| **Lien PCIe** | PCIe Gen 3 x8 actif (Gen 3 x16 max) — mesuré à **6,7 GB/s** H2D par Strata |
| **Driver & OS** | NVIDIA Driver `620.70.06` (CUDA UMD 13.5), Fedora Linux 44 (`Linux 7.3.4-200.fc44.x86_64`) |
| **Toolchain build** | CUDA `nvcc` `V12.9.41`, `x86_64-conda-linux-gnu-g++` `14.4.0`, CMake `4.2.3`, Ninja |
| **Modèle cible** | `Qwen4-35B-A3B-UD-IQ4_XS` (tronc 40 couches `19 GiB` + Engram/PLE `10,73 GiB` en streaming NVMe) — **poids cibles 100 % intacts** |

---

## 2. Analyse des goulots d'étranglement identifiés

1. **Capacité VRAM limitée (`5 825 MiB`) face à `10 240` paires (couche, expert)** :
   - Seul un sous-ensemble d'experts chauds tient sur GPU (`~607–1 120` slots).
   - L'ancien brouillonneur MTP `IQ4_NL` plein vocabulaire (`432 MiB` d'experts + `397 MiB` de tête/logits) faisait chuter la taille de chunk prefill de `2048` à `1024` tokens (`822,6 tok/s` en prefill 5k).
2. **Bug de réservation VRAM dans `--prefill-head-alias`** :
   - Avant notre correctif, `native_head.unload()` remettait `native_head.weight_bytes()` à zéro *avant* le calcul `expert cache auto`, qui ne réservait donc pas les **`417 177 600` octets (~397,9 MiB)** de la tête de sortie. En phase de decode, la tête de sortie débordait en RAM épinglée sur le PCIe à `6,7 GB/s`, faisant chuter le decode à **~19,8 tok/s**.
   - De plus, `o.prefill_chunk` était pré-bridé par le chemin non-alias avant d'atteindre le sélecteur `--prefill-head-alias`, empêchant le passage en chunks `2048` puis `3072`.
3. **Bande passante PCIe portable (`6,7 GB/s`) & DDR4 Zen 3 (`~32 GB/s`)** :
   - En decode, laisser Strata streamer des miss PCIe (`pcie_frac`) ajoute de la latence face aux 8 cœurs AVX2 ; `STRATA_PCIE_FRAC=0` + `STRATA_ADAPT_NOWAIT=1` + épinglage des 8 cœurs physiques (`0,2,4,6,8,10,12,14`) maximise le débit.
   - En prefill, passer des chunks de `2048` à **`3072` tokens** réduit de 3 à 2 le nombre de passes sur ~5,5k tokens, à condition d'autoriser `STRATA_PREFILL_CPU_SHARE_MAX=4096` pour la coopération CPU+GPU.

---

## 3. Modifications du code source effectuées

Toutes les modifications noyau/CPU/CUDA ci-dessous sont **bit-identiques** ou **sans perte sur le modèle cible** (la vérification des tokens brouillons reste exécutée exactement par `UD-IQ4_XS`).

### 3.1. CUDA `q4_lite` Q8 HC-down `RPW=2` (basé sur PR `#7817`)
- [engine/include/strata/kernels/hc_q8_fast_mode.hpp](engine/include/strata/kernels/hc_q8_fast_mode.hpp) *(nouveau fichier)*
- [engine/src/kernels/cuda/fused_gr.cu](engine/src/kernels/cuda/fused_gr.cu) (`launch_q8_fast_down`, `launch_q8_t`)
- **Effet** : sur géométrie `q4_lite` CUDA (`LR` plus petit), regroupe `RPW=2` lignes par bloc CUDA au lieu de `4` (`gr_down_q8_fast_kernel<T, 2, true>`) afin d'augmenter le parallélisme de warps sur les SM Ampere (`sm_86`).

### 3.2. Décodage CPU AVX2 Zen 3 `IQ4_XS` sans chaîne de dépendance (`znver3`)
- [engine/src/kernels/cpu/iq_avx2.cpp](engine/src/kernels/cpu/iq_avx2.cpp) (`Fmt32<23>::decode`)
- [engine/src/quant/x86/dot_avx2.cpp](engine/src/quant/x86/dot_avx2.cpp) (`iq4_xs_lanes`)
- [engine/src/kernels/cpu/iq_avx2_rows.inl](engine/src/kernels/cpu/iq_avx2_rows.inl) (`row_dot`)
- **Effet** :
  - Remplace le décodage séquentiel `vpshufb(kvalues_iq4nl)` suivi de deux `_mm256_sign_epi8` dépendants par deux lookups parallèles `kvalues_iq4nl_abs` et `kvalues_iq4nl_sgn` (**résultat 100 % bit-identique**).
  - Passe à `A = 2` accumulateurs entiers dans `row_dot` pour `NT <= 3` afin de casser la chaîne série de 8 `vpaddd` par bloc sur Zen 3 (**somme entière bit-identique**).

### 3.3. Correction `--prefill-head-alias` & déblocage des chunks `3072`
- [engine/src/program/generate.cpp](engine/src/program/generate.cpp)
- **Effet** :
  - Sauvegarde `prefill_head_alias_bytes = native_head.weight_bytes()` avant `native_head.unload()` et inclut `head_alias_reserve` dans `reserve` et `post_cache_extra_b` (`head_host_spill: false`).
  - Conserve `asked_prefill_chunk` avant le clamp non-alias, ajoute `3072` à la liste `candidates[]` et abaisse la garde de marge à `128 MiB` (avec repli automatique sur allocation si besoin).

### 3.4. Brouillonneur MTP `Q2_0` ultra-léger (0 % de perte sur le modèle cible)
- [terminal/tools/qwen4_mtp_rt.py](terminal/tools/qwen4_mtp_rt.py)
- **Effet** : Ajout de `--experts q2_0` (`Q2_0_ID = 42`, via `MTP_PACK.q2_0`) permettant de compresser uniquement les 256 experts du bloc brouillonneur `blk.40` de **`432 MiB` (`IQ4_NL`) à `216 MiB` (`Q2_0`)**. Cela libère **+135 slots VRAM** pour les experts du modèle cible `UD-IQ4_XS` tout en conservant **~80,3 % d'acceptation draft**.

---

## 4. Compilation ciblée (`sm_86` + `q4_lite` + `znver3`)

```bash
cmake -S engine -B build-q4lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_QUANT_AVX2_EXTRA="-march=znver3;-mtune=znver3"
cmake --build build-q4lite --target strata -j8

# Encodeur vision CPU (0 MiB VRAM)
cmake -S engine/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j8
```

---

## 5. Paramètres runtime retenus (OpenCode 256k)

- **Flags moteur** :
  `--pack pack-trunk40 --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --expert-profile expert-profile-coding.bin --expert-cache auto --ram-keep-gib 4 --vram-reserve-mib 32 --prefill 3072 --spec 2 --lookup-max-t 0 --max-context 262144 --kv int8 --kv-resident 20480 --host-core sibling --pool-cores 0,2,4,6,8,10,12,14 --aux-cpus auto --adapt-async 1 --prompt-cache 6 --conversation-cache-mib 4096 --mtp mtp-rt-q2_0 --mtp-draft-vocab terminal/data/draft_vocab_fr.bin --mtp-q4 all --prefill-head-alias --short-read 0`
- **Variables d'environnement** :
  `STRATA_ENGINE_NICE=0`, `STRATA_PREFILL_CPU_SHARE_MAX=4096`, `STRATA_MTP_ROOM_MIN=8192`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_PCIE_FRAC=0`, Transparent Huge Pages (THP) actif.

---

## 6. Résultats mesurés (sur secteur, `Qwen4-35B-A3B-UD-IQ4_XS`)

### Progression des benchmarks contrôlés (`5,5k` code prompt + `20,3k` Needle-in-a-Haystack)

| Configuration | Contexte & KV | Prefill 5,5k | Decode 5,5k | Decode Thinking | Prefill 20,3k | Decode 20,3k | Temps total 5,5k+256 | Tool + Needle 20k |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp b12974` (`-ub 512`, MTP off) | 128k `q8_0` | 250,1 tok/s (`22,3 s`) | 33,7 tok/s | — | 356,6 tok/s (`57,1 s`) | 29,7 tok/s | — | OK |
| Strata PR `#7774` initial | 256k `int8` | 1 143,8 tok/s (`4,87 s`) | 50,2 tok/s | — | 1 443,7 tok/s (`14,10 s`) | 62,2 tok/s | ~10,0 s | OK |
| `O1_zen3_rpw2_sys` (`znver3` + `RPW=2` + coding profile, sans MTP) | 256k `int8` | 1 147,9 tok/s (`4,85 s`) | 52,3 tok/s | 52,3 tok/s | 1 460,9 tok/s (`13,94 s`) | **74,6 tok/s** | 9,76 s | OK |
| `O3_mtp_spec2` (MTP `IQ4_NL` plein vocab, chunk retombé à 1024) | 256k `int8` | 822,6 tok/s (`6,77 s`) | 56,8 tok/s | 56,1 tok/s | 1 051,6 tok/s (`19,36 s`) | 58,3 tok/s | 11,29 s | OK |
| `R3_mtp_alias` (avant fix bug `--prefill-head-alias` : spill PCIe) | 256k `int8` | 944,6 tok/s (`5,90 s`) | 19,8 tok/s | 21,9 tok/s | 1 366,8 tok/s (`14,89 s`) | 23,3 tok/s | 18,84 s | OK |
| `B6_nomtp_hw_tuned` (`AVX2` + `k8v4` + `nowait` + 8c, sans MTP) | 256k `k8v4` | 1 058,8 tok/s (`5,26 s`) | 56,6 tok/s | 61,9 tok/s | 1 300,6 tok/s (`15,65 s`) | 66,1 tok/s | 9,80 s | OK |
| `L1_mtp_q2_fr_spec2_int8` (MTP `Q2_0`, `alias 2048`, `room 512`) | 256k `int8` | 965,1 tok/s (`5,77 s`) | **70,4 tok/s** | **72,4 tok/s** | 1 384,6 tok/s (`14,70 s`) | 64,4 tok/s | 9,42 s | OK |
| **`P1_N4_uncoupled_pcie0_res32` (Retenu sur `main`)** | **256k `int8`** | **1 224,9 tok/s (`4,55 s`)** | **70,2 tok/s** | **71,3 tok/s** | **1 552,0 tok/s (`13,12 s`)** | **59,3 tok/s** | **8,20 s** | **OK (100 %)** |

### Mesures en conditions réelles OpenCode (`/metrics`, session multi-tours jusqu'à `41 134` tokens)
- `16 152` tokens (`13 665` réutilisés) -> **`68,0 tok/s`**
- `18 511` tokens (`16 374` réutilisés) -> **`66,9 tok/s`**
- `19 968` tokens (`18 624` réutilisés), sortie `1 223` tokens -> **`57,3 tok/s`** (`528/746` drafts acceptés)
- `30 487` tokens (`28 682` réutilisés) -> **`62,7 tok/s`**
- `38 850` tokens (`37 885` réutilisés), sortie `877` tokens -> **`55,2 tok/s`**
- `41 134` tokens (`38 846` réutilisés), sortie `3 488` tokens -> **`50,8 tok/s`** (`1 424/2 138` drafts acceptés)
- **Vision CPU (`strata-vision`)** : `Red` sur PNG 64×64 en `857,6 ms` (`0 MiB` VRAM).
