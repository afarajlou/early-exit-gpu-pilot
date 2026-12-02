#!/usr/bin/env python3
"""
Pilot: does lower average exit depth give lower GPU latency and energy?

Supervisor's request (comment 4): "measure latency and joules against average exit
depth for a small early-exit model on any GPU you can use", using the 64-candidate example.

What this does
--------------
* A small weight-tied ("depth-recurrent") CNN on FETCH-sized inputs (2 x 256 x 256:
  frequency-time and DM-time images), with a cheap exit head after every iteration,
  up to MAX_DEPTH = 8 iterations, batch of 64 candidates.
* Exit depths are ASSIGNED, not learned (an "oracle" exit schedule). This isolates the
  systems question - what happens on the GPU when samples stop at different depths -
  from the accuracy question. Say so when you report it.
* Three execution strategies for the same exit schedule:
    full     : fixed depth, every candidate runs all 8 iterations (baseline)
    masked   : whole batch keeps running until the deepest candidate exits; exited
               candidates are masked (the "naive" implementation in the proposal)
    compact  : after each exit check, finished candidates are removed and the batch
               shrinks (gather), so later iterations run on fewer candidates
* For each exit schedule it reports: average exit depth, nominal compute saving
  (counted per executed block + exit head, vs the full baseline), measured latency
  (median of CUDA-event timings), energy per batch and per candidate (NVML total-energy
  counter over many repetitions), and the "delivered fraction" = measured saving /
  nominal saving.

Run on Google Colab (Runtime > Change runtime type > T4 GPU), or any NVIDIA GPU:
    !pip install nvidia-ml-py matplotlib pandas
    !python pilot_early_exit.py --out results
Takes about 5-15 minutes on a T4. Outputs results/pilot_results.csv, results/pilot.png,
results/summary.txt and results/env.txt.

Honesty notes for the write-up
------------------------------
* Report the GPU model, driver, CUDA/PyTorch versions (saved in env.txt).
* NVML's energy counter is the on-board sensor; short runs are under-sampled, so this
  script repeats each configuration for at least --min-seconds and reports the mean.
  It is not an external power meter.
* The model is untrained and exits are assigned. The pilot measures the systems gap,
  not detection accuracy.
"""
import argparse
import json
import os
import platform
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_DEPTH = 8


# --------------------------------------------------------------------------- model
class Stem(nn.Module):
    """Two input images (2 x 256 x 256) -> feature map C x 64 x 64."""

    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(2, c // 2, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(c // 2, c, 3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(c // 2)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(x)))


class Block(nn.Module):
    """Weight-tied residual block, applied up to MAX_DEPTH times."""

    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, h):
        y = F.relu(self.b1(self.c1(h)))
        return F.relu(h + self.b2(self.c2(y)))


class ExitHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c, 2)

    def forward(self, h):
        return self.fc(h.mean(dim=(2, 3)))


class EarlyExitNet(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.stem = Stem(c)
        self.block = Block(c)
        self.head = ExitHead(c)

    # --- execution strategies -------------------------------------------------
    def run_full(self, x, depths):
        h = self.stem(x)
        for _ in range(MAX_DEPTH):
            h = self.block(h)
            logits = self.head(h)
        return logits

    def run_masked(self, x, depths):
        """Loop until the deepest candidate is done; exited candidates are masked."""
        h = self.stem(x)
        out = torch.zeros(x.shape[0], 2, device=x.device, dtype=h.dtype)
        dmax = int(depths.max().item())
        for it in range(1, dmax + 1):
            # Exited rows keep running (their slots sit idle in effect); their answer
            # was already captured at their exit depth, so no copy of h is needed.
            h = self.block(h)
            logits = self.head(h)
            done_now = (depths == it).view(-1, 1)
            out = torch.where(done_now, logits, out)
        return out

    def run_compact(self, x, depths):
        """Remove finished candidates after every exit check (batch shrinks)."""
        h = self.stem(x)
        idx = torch.arange(x.shape[0], device=x.device)
        d = depths
        out = torch.zeros(x.shape[0], 2, device=x.device, dtype=h.dtype)
        it = 0
        while h.shape[0] > 0:
            it += 1
            h = self.block(h)
            logits = self.head(h)
            done = d == it
            out[idx[done]] = logits[done]
            keep = ~done
            h, idx, d = h[keep], idx[keep], d[keep]
        return out


# ------------------------------------------------------------- exit schedules
def schedules(batch):
    """Exit-depth schedules for one batch. Each value is the iteration at which a
    candidate stops (1..MAX_DEPTH)."""
    S = {}
    S["all_8 (fixed depth)"] = [MAX_DEPTH] * batch
    # the proposal's example: half settle after 2 iterations, half need all 8
    S["half_2_half_8"] = [2] * (batch // 2) + [MAX_DEPTH] * (batch - batch // 2)
    # most candidates easy, a few hard (skewed difficulty), with one straggler at 8
    for frac_easy in (0.75, 0.9, 0.97):
        n_easy = int(round(frac_easy * batch))
        S[f"{int(frac_easy*100)}%_at_2_rest_8"] = [2] * n_easy + [MAX_DEPTH] * (batch - n_easy)
    # everyone exits at the same shallower depth (no straggler): upper bound on savings
    for k in (2, 4, 6):
        S[f"all_{k}"] = [k] * batch
    # a spread of depths
    S["uniform_1_to_8"] = [1 + (i % MAX_DEPTH) for i in range(batch)]
    return S


def nominal_cost(depths, block_cost, head_cost, stem_cost):
    """Work actually required if every candidate stopped exactly at its exit depth."""
    return sum(stem_cost + d * (block_cost + head_cost) for d in depths)


# ------------------------------------------------------------------- measuring
class Energy:
    """NVML total-energy counter (mJ), Volta and newer; falls back to None."""

    def __init__(self, dev_index):
        self.ok = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(dev_index)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.name = pynvml.nvmlDeviceGetName(self.h)
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.err = repr(e)

    def read_mj(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.ok else None


def time_one(fn, reps):
    """Median latency in ms of fn() using CUDA events."""
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


def energy_per_call(fn, energy, min_seconds):
    """Mean joules per call over a loop lasting at least min_seconds."""
    if not energy.ok:
        return None
    torch.cuda.synchronize()
    n = 0
    e0 = energy.read_mj()
    t0 = time.time()
    while time.time() - t0 < min_seconds:
        for _ in range(20):
            fn()
        n += 20
        torch.cuda.synchronize()
    e1 = energy.read_mj()
    return (e1 - e0) / 1000.0 / n


def idle_power(energy, seconds=5):
    if not energy.ok:
        return None
    torch.cuda.synchronize()
    e0 = energy.read_mj()
    time.sleep(seconds)
    e1 = energy.read_mj()
    return (e1 - e0) / 1000.0 / seconds


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--reps", type=int, default=200, help="timed repetitions per config")
    ap.add_argument("--min-seconds", type=float, default=10.0, help="energy loop length")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. On Colab: Runtime > Change runtime type > GPU.")
    if args.quick:
        args.reps, args.min_seconds = 20, 1.0

    dev = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    torch.backends.cudnn.benchmark = True

    model = EarlyExitNet(args.channels).to(dev).to(dtype).eval()
    x = torch.randn(args.batch, 2, 256, 256, device=dev, dtype=dtype)

    # per-module costs in MACs, for the nominal saving (counted, not average depth)
    c = args.channels
    stem_cost = (2 * (c // 2) * 9 * 128 * 128) + ((c // 2) * c * 9 * 64 * 64)
    block_cost = 2 * (c * c * 9 * 64 * 64)
    head_cost = c * 64 * 64 + c * 2  # pooling + linear

    energy = Energy(0)
    env = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "dtype": args.dtype,
        "batch": args.batch,
        "channels": c,
        "max_depth": MAX_DEPTH,
        "nvml_energy": energy.ok,
        "nvml_error": None if energy.ok else getattr(energy, "err", None),
    }
    try:
        import pynvml

        env["driver"] = pynvml.nvmlSystemGetDriverVersion()
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps(env, indent=2))
    with open(os.path.join(args.out, "env.txt"), "w") as f:
        json.dump(env, f, indent=2)

    p_idle = idle_power(energy)
    print(f"idle power (W): {p_idle}")

    rows = []
    full_depths = torch.full((args.batch,), MAX_DEPTH, device=dev, dtype=torch.long)
    nominal_full = nominal_cost([MAX_DEPTH] * args.batch, block_cost, head_cost, stem_cost)

    with torch.inference_mode():
        # warm-up (cuDNN autotune for every batch size compaction can produce)
        for _ in range(10):
            model.run_full(x, full_depths)
        for bs in range(1, args.batch + 1):
            model.block(model.stem(x[:bs]))
        torch.cuda.synchronize()

        base_ms, base_p95 = time_one(lambda: model.run_full(x, full_depths), args.reps)
        base_j = energy_per_call(lambda: model.run_full(x, full_depths), energy, args.min_seconds)
        print(f"baseline fixed depth: {base_ms:.3f} ms/batch, {base_j} J/batch")

        for name, dl in schedules(args.batch).items():
            depths = torch.tensor(dl, device=dev, dtype=torch.long)
            avg_depth = sum(dl) / len(dl)
            nominal_saving = 1 - nominal_cost(dl, block_cost, head_cost, stem_cost) / nominal_full
            for strat in ("masked", "compact"):
                fn = (lambda m=model, d=depths: m.run_masked(x, d)) if strat == "masked" else (
                    lambda m=model, d=depths: m.run_compact(x, d))
                for _ in range(5):
                    fn()
                ms, p95 = time_one(fn, args.reps)
                j = energy_per_call(fn, energy, args.min_seconds)
                lat_saving = 1 - ms / base_ms
                en_saving = None if (j is None or base_j is None) else 1 - j / base_j
                row = {
                    "schedule": name,
                    "strategy": strat,
                    "avg_exit_depth": round(avg_depth, 3),
                    "nominal_saving_pct": round(100 * nominal_saving, 1),
                    "latency_ms_median": round(ms, 3),
                    "latency_ms_p95": round(p95, 3),
                    "latency_saving_pct": round(100 * lat_saving, 1),
                    "energy_J_per_batch": None if j is None else round(j, 4),
                    "energy_mJ_per_candidate": None if j is None else round(1000 * j / args.batch, 3),
                    "energy_saving_pct": None if en_saving is None else round(100 * en_saving, 1),
                    "delivered_fraction_latency": None if nominal_saving <= 0 else round(lat_saving / nominal_saving, 2),
                    "delivered_fraction_energy": None if (en_saving is None or nominal_saving <= 0) else round(en_saving / nominal_saving, 2),
                }
                rows.append(row)
                print(row)

    # ---- save
    import csv

    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "pilot_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def get(sched, strat, key):
        for r in rows:
            if r["schedule"] == sched and r["strategy"] == strat:
                return r[key]

    lines = [
        f"GPU: {env['gpu']}  dtype: {args.dtype}  batch: {args.batch}  max depth: {MAX_DEPTH}",
        f"Fixed-depth baseline: {base_ms:.3f} ms/batch"
        + ("" if base_j is None else f", {1000*base_j/args.batch:.3f} mJ/candidate"),
        "",
        "Proposal's example (half exit at 2, half at 8):",
    ]
    for strat in ("masked", "compact"):
        lines.append(
            f"  {strat:8s} avg depth {get('half_2_half_8', strat, 'avg_exit_depth')}, "
            f"nominal saving {get('half_2_half_8', strat, 'nominal_saving_pct')}%, "
            f"latency saving {get('half_2_half_8', strat, 'latency_saving_pct')}%, "
            f"energy saving {get('half_2_half_8', strat, 'energy_saving_pct')}%"
        )
    lines.append("")
    def chg(v):
        if v is None:
            return "[no energy reading]"
        return f"cut it by {abs(v):.0f}%" if v >= 0 else f"raised it by {abs(v):.0f}%"

    def pair(strat):
        lat = get("half_2_half_8", strat, "latency_saving_pct")
        en = get("half_2_half_8", strat, "energy_saving_pct")
        lat_s = f"{'cut' if lat >= 0 else 'raised'} latency by {abs(lat):.0f}%"
        en_s = "" if en is None else f" and energy per candidate by {abs(en):.0f}%{'' if (en >= 0) == (lat >= 0) else ' (opposite direction: rewrite by hand)'}"
        return lat_s + en_s

    lines.append("Sentence for the proposal (insert after '...so latency barely falls.'; add your repo link):")
    lines.append(
        f"  A pilot of mine on an {env['gpu']} (untrained eight-iteration early-exit CNN, batch 64, "
        f"half exiting after two iterations) {pair('masked')} with masking, and {pair('compact')} "
        f"with compaction ([GitHub link])."
    )
    lines.append("  Check: does the sentence read correctly? If energy moved the other way from latency, rewrite it.")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(summary + "\n")

    # ---- plot
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key, label in (
            (axes[0], "latency_ms_median", "Latency per batch (ms, median)"),
            (axes[1], "energy_mJ_per_candidate", "Energy per candidate (mJ)"),
        ):
            for strat, marker in (("masked", "o"), ("compact", "s")):
                pts = [(r["avg_exit_depth"], r[key]) for r in rows if r["strategy"] == strat and r[key] is not None]
                if pts:
                    pts.sort()
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, linestyle="", label=strat)
            base = base_ms if key.startswith("latency") else (None if base_j is None else 1000 * base_j / args.batch)
            if base is not None:
                ax.axhline(base, color="grey", linestyle="--", linewidth=1, label="fixed depth 8")
            ax.set_xlabel("Average exit depth (of 8)")
            ax.set_ylabel(label)
            ax.legend(frameon=False)
        fig.suptitle(f"Early-exit pilot, batch {args.batch}, {env['gpu']}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "pilot.png"), dpi=150)
        print(f"saved {os.path.join(args.out, 'pilot.png')}")
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
