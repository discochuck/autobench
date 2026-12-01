# RX 9070 XT reference ceilings

Reuse the measured 630.84 GB/s HIP read bandwidth and 139.79 TFLOP/s FP16 GEMM from the same board. The Q4 tensor accounting gives 4.124 GB per target pass. At 3,616 populated tokens the FP8 cache estimate adds 0.143 GB, yielding about 148 decode tok/s if all traffic were device-resident. Treat dense GEMM at 50% of measured peak, including the attention work at the short prompt length, as a prefill reference of about 6,126 tok/s. Host-backed experts, dequantisation, small routed GEMMs, and kernel costs reduce both. The deployed reference is about 48% of the decode estimate and 19% of the short prefill estimate.

[Method and measurements](../inkling-abliterated-14g-20261201-023545/THEORY.md) · [Board data](../kintsugi-27b/rdna4-native/hardware.json)
