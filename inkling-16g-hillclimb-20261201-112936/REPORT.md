# Inkling 2 Mini Abliterated Aggressive at 128K under 16 GiB

No candidate passed screening. The deployed control remains the best verified setting.

Maya v1.1.87 ran the deployed UD-Q4_K_XL checkpoint on the RX 9070 XT under ROCm/WSL. Each arm allocated 131,072 tokens in one FP8 KV slot with drafting off. The board guard sampled every 200 ms with a 16,384 MiB threshold. Promotion required 256 MiB of measured headroom. Windows power plan and host idleness were checked around each arm.

| Fresh control at 3,616 input tokens | Median | n | Reference ceiling |
|---|---:|---:|---:|
| Decode (output tok/s) | 69.09 | 6 | ≈148 tok/s |
| Cold prefill (input tok/s) | 1,144.09 | 6 | ≈6,126 tok/s |
| Client TTFT (s) | 3.16 | 6 | — |

[Plan](PLAN.md) · [Ceiling calculation](THEORY.md) · [Pins](pins.json) · [Ledger](ledger.jsonl) · [Campaign log](campaign.log)

## Bracketed screening

Each arm used six cold 3,616-token requests and two cold 15,904-token requests with a 128-token cap. Decode timing begins after the first streamed token. Prefill comes from the engine timer. Each metric compares to the faster adjacent control.

- **5,120-token chunk**. Rejected. First bracket had best throughput -1.5% (3616/prefill), worst measured change -6.2% (15904/decode), greedy tokens differed, GPU headroom 481 MiB. [Card](cards/chunk5120/benchmark.png) · [Numeric receipt](cards/chunk5120/benchmark-metrics.json)
- **960 MiB reserve**. Rejected. First bracket had best throughput +1.2% (15904/decode), worst measured change -0.1% (15904/prefill), greedy tokens matched, GPU headroom 416 MiB. [Card](cards/reserve960/benchmark.png) · [Numeric receipt](cards/reserve960/benchmark-metrics.json)
- **Expert prefetch (8)**. Rejected. First bracket had best throughput +0.1% (15904/prefill), worst measured change -47.2% (3616/decode), greedy tokens matched, GPU headroom 604 MiB. [Card](cards/prefetch8/benchmark.png) · [Numeric receipt](cards/prefetch8/benchmark-metrics.json)

The 5,120-token chunk left room for 1,612 resident experts versus 1,692 in the control. At 15.9K input the recorded expert hit rate fell from 94.73% to 92.10%. [Control trace](arms/control-start/protocol.log) · [Larger-chunk trace](arms/chunk5120/protocol.log)

The 960 MiB reserve raised residency to 1,731 experts at a cost of about 190 MiB peak VRAM. Prefetch raised the short-input expert hit rate from 95.92% to 98.17% and almost halved decode throughput. The runtime uses an extra routing pass and stream dependencies for each prefetch prediction. Their individual costs were outside this measurement. [Smaller-reserve trace](arms/reserve960/protocol.log) · [Prefetch trace](arms/prefetch8/protocol.log)

[Card](cards/overview/benchmark.png) · [Numeric receipt](cards/overview/benchmark-metrics.json)

## Populated context sweep

One cold request per populated length at the same 131,072-token allocation.

| Populated input | Setting | Decode tok/s | Prefill tok/s | Client TTFT (s) | n |
|---:|---|---:|---:|---:|---:|
| 3,616 | capacity-control | 64.50 | 973.59 | 3.72 | 1 |
| 7,712 | capacity-control | 66.42 | 1,097.82 | 7.03 | 1 |
| 15,904 | capacity-control | 64.15 | 1,022.92 | 15.55 | 1 |
| 32,288 | capacity-control | 61.75 | 893.71 | 36.14 | 1 |
| 65,056 | capacity-control | 55.39 | 710.97 | 91.52 | 1 |
| 130,592 | capacity-control | 49.66 | 506.33 | 257.96 | 1 |

[Card](cards/capacity/benchmark.png) · [Numeric receipt](cards/capacity/benchmark-metrics.json)

All six throughput samples completed before the run was interrupted. The native arm lacks an orderly guard exit receipt, so these samples describe throughput only. [Interrupted sweep receipt](interrupted-capacity.json) · [Raw samples](arms/capacity-control/samples.jsonl)

## Native qualification

| Setting | Check | Populated input | Result | Prefill tok/s |
|---|---|---:|---|---:|
| capacity-control | arithmetic | 27 | Exact | 133.40 |
| capacity-control | held-reason | 50 | Exact | 203.92 |
| capacity-control | held-tool | 123 | Exact | 216.32 |
| capacity-control | held-tool-result | 170 | Exact | 302.98 |
| capacity-control | retrieve-half | 65,043 | Failed | 709.77 |
| capacity-control | retrieve-near-full | 130,589 | Interrupted | — |

[Native exact-answer evidence](qualification.json) · [Selected launch](best-config.json)

## Gateway requalification

| Populated input | Exact retrieval | Prefill tok/s | Client TTFT (s) |
|---:|---|---:|---:|
| 64,993 | Exact | 687.00 | 113.72 |
| 129,811 | Exact | 504.10 | 257.94 |

Both cold gateway requests returned the exact code. The 16 GiB guard and Pi file-read smoke test passed.

[Gateway receipts](gateway-qualification/summary.json)
- [Half context](gateway-qualification/65000.json)
- [Near-full context](gateway-qualification/129800.json)
- [GPU guard](gateway-qualification/gpu-receipt.json)
- [Pi tool smoke](gateway-qualification/pi-smoke.json)
- [First startup failure](gateway-qualification/first-start.log)

[Gateway card](cards/gateway/benchmark.png) · [Numeric receipt](cards/gateway/benchmark-metrics.json)

## Runtime state

The native Labflow run was abandoned following an interruption and a later host restart. The port 18893 tuning files were left unchanged.
