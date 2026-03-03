"""Generate a single combined plot with all PS-DAQ channels overlaid."""
from __future__ import annotations

import sys
import io
from pathlib import Path

import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def open_h5(p: Path) -> h5py.File:
    try:
        return h5py.File(p, "r")
    except OSError:
        return h5py.File(p, "r", libver="latest", swmr=True)


def main() -> None:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    files = sorted(base.glob("*.h5"))

    # Collect only PS-DAQ channels
    channels: dict[str, dict] = {}
    for p in files:
        if "PS-DAQ" not in p.name:
            continue
        print(f"  Reading {p.name[:70]} ...")
        sys.stdout.flush()
        with open_h5(p) as f:
            for k in sorted(f.keys()):
                if not k.startswith("DataStream_"):
                    continue
                ds = f[k]
                pv = k
                if "channels_info" in ds and ds["channels_info"].shape[0] > 0:
                    raw = ds["channels_info"][0]["pv_name"]
                    pv = raw.decode("utf-8", errors="replace").strip("\x00").strip() or k
                if "block_headers" not in ds or ds["block_headers"].shape[0] == 0:
                    continue
                if "payloads" not in ds or ds["payloads"].shape[0] == 0:
                    continue
                bh = ds["block_headers"][:]
                pay = ds["payloads"][:]
                if "avg" not in pay.dtype.names:
                    continue
                ts = bh["timestamp"].astype(np.float64) / 1e9
                avg = pay["avg"].astype(np.float64)
                n = min(len(ts), len(avg))
                channels.setdefault(pv, {"t": [], "v": []})
                channels[pv]["t"].append(ts[:n])
                channels[pv]["v"].append(avg[:n])

    # Concatenate and sort per channel
    for pv in channels:
        t = np.concatenate(channels[pv]["t"])
        v = np.concatenate(channels[pv]["v"])
        order = np.argsort(t)
        channels[pv] = {"t": t[order], "v": v[order]}

    print(f"\nTotal PS channels: {len(channels)}")

    # Separate raw vs processed for two subplots
    raw_pvs = sorted(pv for pv in channels if "_RAW_" in pv)
    proc_pvs = sorted(pv for pv in channels if "_RAW_" not in pv)

    fig, (ax_raw, ax_proc) = plt.subplots(2, 1, figsize=(20, 12), sharex=True)
    cmap_raw = plt.cm.tab10(np.linspace(0, 1, max(len(raw_pvs), 1)))
    cmap_proc = plt.cm.tab10(np.linspace(0, 1, max(len(proc_pvs), 1)))

    # Raw channels
    for i, pv in enumerate(raw_pvs):
        d = channels[pv]
        t_h = (d["t"] - d["t"][0]) / 3600.0
        short = pv.split(":")[-1].replace("@DS:0_0125", "") if ":" in pv else pv
        ax_raw.plot(t_h, d["v"], linewidth=0.5, color=cmap_raw[i % len(cmap_raw)],
                    label=short, alpha=0.85)

    ax_raw.set_ylabel("Raw ADC Value", fontsize=12)
    ax_raw.set_title("PS-DAQ Raw Channels (all 20 overlaid)", fontsize=14)
    ax_raw.legend(fontsize=7, ncol=5, loc="upper right", framealpha=0.9)
    ax_raw.grid(True, alpha=0.3)

    # Processed channels
    for i, pv in enumerate(proc_pvs):
        d = channels[pv]
        t_h = (d["t"] - d["t"][0]) / 3600.0
        short = pv.split(":")[-1].replace("@DS:0_0125", "") if ":" in pv else pv
        ax_proc.plot(t_h, d["v"], linewidth=0.5, color=cmap_proc[i % len(cmap_proc)],
                     label=short, alpha=0.85)

    ax_proc.set_xlabel("Time (hours)", fontsize=12)
    ax_proc.set_ylabel("Engineering Value", fontsize=12)
    ax_proc.set_title("PS-DAQ Processed Channels (all 20 overlaid)", fontsize=14)
    ax_proc.legend(fontsize=7, ncol=5, loc="upper right", framealpha=0.9)
    ax_proc.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path("plots") / "trends_PS-DAQ_all_combined.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
