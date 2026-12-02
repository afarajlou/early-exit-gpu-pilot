# early-exit-gpu-pilot

A small pilot for my DPhil proposal *Hardware-Aware Adaptive-Depth Inference for Real-Time Scientific Data Processing*.

**Question:** when samples in a GPU batch exit an early-exit network at different depths, how much of the arithmetic saving turns into lower latency and energy?

## Setup
- **Model:** an untrained weight-tied ("depth-recurrent") CNN on FETCH-sized inputs (2 × 256 × 256). Up to 8 iterations, with an exit head after each one. fp16, batch 64.
- **Exits are forced, not learned.** Exit depths are assigned, so the pilot isolates the systems question (what the GPU does when samples stop at different depths) from accuracy.
- **Strategies compared:**
  - **fixed depth:** all candidates run 8 iterations (the baseline).
  - **masked:** the batch keeps running until its deepest candidate exits; finished candidates are masked.
  - **compact:** finished candidates are removed after each exit check, so the batch shrinks.
- **Measurement:**
  - Latency: median of 200 CUDA-event timings per configuration.
  - Energy: NVML total-energy counter over loops of at least 10 s per configuration.
  - Nominal saving: counted from the executed blocks and exit heads, against the fixed-depth baseline.
- **Hardware:** Google Colab, NVIDIA Tesla T4, driver 580.82.07, CUDA 13.0, PyTorch 2.14.1. Two full runs.

## Main result: half the batch exits after 2 of 8 iterations (nominal saving 36%)
Saving against fixed depth; negative means slower or more energy.

| Strategy | Run 1 latency | Run 1 energy/candidate | Run 2 latency | Run 2 energy/candidate |
|---|---|---|---|---|
| masked | −20% | −20% | −16% | −15% |
| compact | +17% | +19% | +20% | +22% |

Masking recovers none of the saving: one candidate that runs to full depth keeps the whole batch running. Compaction recovers about half to two-thirds of the nominal saving.

**Correction to the masked numbers above.** The version of the script used for these two runs updated exited candidates' state with an extra `torch.where` copy on every iteration. That copy is not needed and made masking look 12–20% *worse* than fixed depth. The current `pilot_early_exit.py` removes it. Its outputs are identical, checked against a per-sample reference, and masking should then show roughly no change from fixed depth. Either way masking saves nothing, which is all the proposal claims. The compaction numbers are unaffected.

## Run 2, all exit schedules (saving against fixed depth; negative means slower or more energy)
| Schedule | Avg depth | Nominal saving | Masked latency | Masked energy | Compact latency | Compact energy |
|---|---|---|---|---|---|---|
| all 8 (fixed) | 8.0 | 0% | −12.5% | −11.6% | −13.4% | −11.7% |
| half at 2, half at 8 | 5.0 | 36.2% | −16.1% | −14.9% | +19.9% | +22.2% |
| 75% at 2, rest at 8 | 3.5 | 54.3% | −23.0% | −22.3% | +35.5% | +37.4% |
| 90% at 2, rest at 8 | 2.6 | 65.7% | −37.2% | −26.4% | +48.4% | +50.8% |
| 97% at 2, rest at 8 | 2.2 | 70.2% | −25.6% | −21.4% | +51.9% | +53.3% |
| all at 2 | 2.0 | 72.5% | +56.2% | +57.2% | +57.9% | +59.4% |
| all at 4 | 4.0 | 48.3% | +26.5% | +30.2% | +30.7% | +33.3% |
| all at 6 | 6.0 | 24.2% | −1.6% | +2.0% | +3.4% | +6.7% |
| uniform 1–8 | 4.5 | 42.3% | −28.9% | −24.6% | +22.7% | +26.0% |

The fixed-depth baseline was 41.5 ms per batch and 44.7 mJ per candidate. Full numbers are in `results*/pilot_results.csv`, and the plots are in `results*/pilot.png`.

## Limitations
- **Untrained model, forced exits:** the pilot says nothing about detection accuracy.
- **Unlocked clocks:** Colab does not allow locking GPU clocks, and the T4 may throttle as it warms up. The baseline is measured first, so later configurations may look slightly worse. Run-to-run differences of a few percent come from this.
- **Energy source:** the on-board NVML sensor, not an external meter. Long loops reduce under-sampling, but don't remove it.
- **Compaction overhead:** even with no early exits, the compact code path costs about 12% more than the plain fixed-depth loop. It copies the batch and synchronises with the CPU on every exit check. Its savings are therefore a conservative, naive-PyTorch lower bound; a fused CUDA compaction kernel should do better. The proposal's Stage 1 adds locked clocks, an external meter, Nsight profiling and hand-written CUDA kernels.

## Reproduce
```
pip install nvidia-ml-py
python pilot_early_exit.py --out results
```
This needs an NVIDIA GPU from the Volta generation or newer for the energy counter, and takes about 10 minutes on a T4.
