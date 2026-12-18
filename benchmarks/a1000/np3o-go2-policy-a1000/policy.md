# LocomotionWithNP3O (Go2) · `np3o-go2-policy-a1000`

Robotic policy · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `np3o-go2-policy`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **0.486 ms** (rounds: 0.490, 0.486, 0.483 ms, 50 inferences per round) |
| Equivalent rate | **2055.67 FPS** |
| Probe latency | 0.494 ms |
| NPU memory | 0.5 MiB (weights 0.5 MiB, internal 0.1 MiB, I/O 0.0 MiB) |
| Stability | 10188 inferences in 5.00 s, 0 failures |
| Model UID | `0x54ce33dc` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `obs_hist` | 1x225x1x1 | INT16 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/np3o-go2-policy-a1000/`, compiled from [`conversion/configs/a1000/np3o-go2-policy-a1000/policy.yaml`](../../../conversion/configs/a1000/np3o-go2-policy-a1000/policy.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `np3o-go2-policy.ModelGraph.bin` | 184 | `703efaae0e4456bcc8abc7c1db28f0c62dee5261ece3994f14aee0cad1807629` |
| `np3o-go2-policy.ModelGraph.bin.txt` | 3,039 | `2e17135650c9e75c5bdc822f27694ae3d926673cb547b177ed48c8ecbb246dfa` |
| `np3o-go2-policy.meta` | 1,565 | `faa4ae9a600b1495bae16332e99019e32c047d24116c381f485c97f80cbe4a3e` |
| `np3o-go2-policy.sdag.bin` | 13,568 | `4cb570c6f7c0b664e9f8356eb1a3375bb420d99bc2fe7697bf366cb3d86c9953` |
| `weights.bin` | 488,832 | `77f37b56c0a0d8b7fee4f433a059f132e37f52e6c4026fba1eaf46b294317d44` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 np3o-go2-policy
sh tools/benchmark.sh np3o-go2-policy --chip a1000
```
