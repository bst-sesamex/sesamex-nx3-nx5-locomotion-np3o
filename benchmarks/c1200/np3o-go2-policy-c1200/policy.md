# LocomotionWithNP3O (Go2) · `np3o-go2-policy-c1200`

Robotic policy · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `np3o-go2-policy`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **0.412 ms** (rounds: 0.412, 0.411, 0.414 ms, 50 inferences per round) |
| Equivalent rate | **2425.65 FPS** |
| Probe latency | 0.421 ms |
| NPU memory | 0.5 MiB (weights 0.5 MiB, internal 0.1 MiB, I/O 0.0 MiB) |
| Stability | 12272 inferences in 5.00 s, 0 failures |
| Model UID | `0x67324e28` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `obs_hist` | 1x225x1x1 | INT16 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/np3o-go2-policy-c1200/`, compiled from [`conversion/configs/c1200/np3o-go2-policy-c1200/policy.yaml`](../../../conversion/configs/c1200/np3o-go2-policy-c1200/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `np3o-go2-policy.ModelGraph.bin` | 192 | `390847012c18158d1a52acd3a21b417c13ec883287742c94a6caa59f20567139` |
| `np3o-go2-policy.ModelGraph.bin.txt` | 3,181 | `5aaea77f700dac92e1eb0b7878836067c89ab33e1efb0fe1662bb4bcc4572819` |
| `np3o-go2-policy.meta` | 1,563 | `106e9313be5b10ef1139da4be32599881964b41b3390219ab8738079042363ba` |
| `np3o-go2-policy.sdag.bin` | 14,080 | `012b4a05c2e91edc739ebb76b68254f367d90be3f896f6c889d6e6ee6eb6fd33` |
| `weights.bin` | 489,984 | `0efd2da5fd58917cc644cade55ec40b1007e2bbae0593b223a3e2e637514f8d9` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 np3o-go2-policy
sh tools/benchmark.sh np3o-go2-policy --chip c1200
```
