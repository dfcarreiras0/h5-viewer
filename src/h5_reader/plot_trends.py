"""Generate trend plots from HDF5 DAN archive files."""
from __future__ import annotations

import sys
import io
from pathlib import Path
from collections import defaultdict

import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Force UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def open_h5(p: Path) -> h5py.File:
    try:
        return h5py.File(p, "r")
    except OSError:
        return h5py.File(p, "r", libver="latest", swmr=True)


def extract_trends(base: Path) -> dict[str, dict]:
    """Extract time-series trend data grouped by channel PV name.

    Returns a dict  pv_name -> {
        "times": np.ndarray (seconds),
        "avg":   np.ndarray,
        "min":   np.ndarray,
        "max":   np.ndarray,
        "family": str,
    }
    """
    files = sorted(base.glob("*.h5"))
    if not files:
        print(f"No .h5 files found in {base}")
        return {}

    # We collect per-channel data across all files, ordered by file timestamp
    channel_data: dict[str, dict] = {}

    for idx, p in enumerate(files, 1):
        name = p.name
        print(f"  [{idx}/{len(files)}] Reading {name} ...")
        sys.stdout.flush()

        # Classify family
        if "EQDD1" in name:
            family = "EQDD1"
        elif "EQDD2" in name:
            family = "EQDD2"
        elif "PS-DAQ" in name and "Processed" in name:
            family = "PS-DAQ-Processed"
        elif "PS-DAQ" in name:
            family = "PS-DAQ-Raw"
        else:
            family = "UNKNOWN"

        with open_h5(p) as f:
            ds_keys = sorted(k for k in f.keys() if k.startswith("DataStream_"))

            for ds_name in ds_keys:
                ds = f[ds_name]

                # Get channel PV name
                pv = ds_name  # fallback
                if "channels_info" in ds and ds["channels_info"].shape[0] > 0:
                    ci = ds["channels_info"][0]
                    pv = ci["pv_name"].decode("utf-8", errors="replace").strip("\x00").strip()
                    if not pv:
                        pv = ds_name

                # Get block_headers for time axis
                if "block_headers" not in ds or ds["block_headers"].shape[0] == 0:
                    continue
                if "payloads" not in ds or ds["payloads"].shape[0] == 0:
                    continue

                bh = ds["block_headers"][:]
                pay = ds["payloads"][:]

                if "avg" not in pay.dtype.names:
                    continue

                # Build time axis from block_headers
                # Each block_header has a timestamp (ns) and size_samples
                # Payloads are the aggregated stats per block (min/max/avg/num)
                # We use the block timestamp as the x-axis
                ts = bh["timestamp"].astype(np.float64) / 1e9  # to seconds

                avg_vals = pay["avg"].astype(np.float64)
                min_vals = pay["min"].astype(np.float64) if "min" in pay.dtype.names else avg_vals
                max_vals = pay["max"].astype(np.float64) if "max" in pay.dtype.names else avg_vals

                # Trim to matching length (they should match)
                n = min(len(ts), len(avg_vals))
                ts = ts[:n]
                avg_vals = avg_vals[:n]
                min_vals = min_vals[:n]
                max_vals = max_vals[:n]

                if pv not in channel_data:
                    channel_data[pv] = {
                        "times": [],
                        "avg": [],
                        "min": [],
                        "max": [],
                        "family": family,
                    }

                channel_data[pv]["times"].append(ts)
                channel_data[pv]["avg"].append(avg_vals)
                channel_data[pv]["min"].append(min_vals)
                channel_data[pv]["max"].append(max_vals)

    # Concatenate and sort by time per channel
    for pv, data in channel_data.items():
        times = np.concatenate(data["times"])
        avg = np.concatenate(data["avg"])
        mn = np.concatenate(data["min"])
        mx = np.concatenate(data["max"])

        order = np.argsort(times)
        data["times"] = times[order]
        data["avg"] = avg[order]
        data["min"] = mn[order]
        data["max"] = mx[order]

    return channel_data


def plot_trends(channel_data: dict[str, dict], output_dir: Path) -> list[Path]:
    """Generate trend plots grouped by family, returns list of output files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_files: list[Path] = []

    # Group channels by family
    families: dict[str, list[str]] = defaultdict(list)
    for pv, data in channel_data.items():
        families[data["family"]].append(pv)

    for family in sorted(families):
        pvs = sorted(families[family])
        n_channels = len(pvs)

        # Skip uint64 timestamp channels (huge values, not useful as trend)
        pvs_filtered = [pv for pv in pvs if "TIMESTAMP" not in pv.upper()]
        if not pvs_filtered:
            continue

        pdf_path = output_dir / f"trends_{family}.pdf"
        png_overview = output_dir / f"trends_{family}_overview.png"

        print(f"\n  Plotting {family}: {len(pvs_filtered)} channels -> {pdf_path.name}")
        sys.stdout.flush()

        # ── PDF with one page per channel ──
        with PdfPages(str(pdf_path)) as pdf:
            for pv in pvs_filtered:
                d = channel_data[pv]
                t = d["times"]
                avg = d["avg"]
                mn = d["min"]
                mx = d["max"]

                # Convert time to hours for readability
                t_hours = (t - t[0]) / 3600.0 if len(t) > 0 else t

                fig, ax = plt.subplots(figsize=(12, 4))
                ax.fill_between(t_hours, mn, mx, alpha=0.2, color="steelblue", label="min-max")
                ax.plot(t_hours, avg, linewidth=0.5, color="steelblue", label="avg")
                ax.set_title(pv, fontsize=10)
                ax.set_xlabel("Time (hours)")
                ax.set_ylabel("Value")
                ax.legend(loc="upper right", fontsize=8)
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        output_files.append(pdf_path)

        # ── Overview PNG: all channels in subplots ──
        n = len(pvs_filtered)
        cols = 2 if n > 1 else 1
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(16, 3 * rows), squeeze=False)
        fig.suptitle(f"{family} - All Channels Overview", fontsize=14, y=1.0)

        for i, pv in enumerate(pvs_filtered):
            r, c = divmod(i, cols)
            ax = axes[r][c]
            d = channel_data[pv]
            t = d["times"]
            avg = d["avg"]
            mn = d["min"]
            mx = d["max"]
            t_hours = (t - t[0]) / 3600.0 if len(t) > 0 else t

            ax.fill_between(t_hours, mn, mx, alpha=0.2, color="steelblue")
            ax.plot(t_hours, avg, linewidth=0.5, color="steelblue")
            # Short label: last part of PV name
            short = pv.split(":")[-1] if ":" in pv else pv
            ax.set_title(short, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)

        # Hide unused axes
        for i in range(n, rows * cols):
            r, c = divmod(i, cols)
            axes[r][c].set_visible(False)

        fig.tight_layout()
        fig.savefig(str(png_overview), dpi=150, bbox_inches="tight")
        plt.close(fig)
        output_files.append(png_overview)
        print(f"    -> {png_overview.name}")

    return output_files


def main() -> None:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    output_dir = Path(".") / "plots"

    print(f"Extracting trends from {base} ...")
    channel_data = extract_trends(base)
    if not channel_data:
        print("No data extracted.")
        return

    print(f"\nChannels found: {len(channel_data)}")
    print("Generating plots ...")
    files = plot_trends(channel_data, output_dir)

    print(f"\nDone. Generated {len(files)} files in {output_dir}/:")
    for f in files:
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
