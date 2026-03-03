"""Deep analysis of all HDF5 files in a directory."""
from __future__ import annotations

import sys
import io
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

import h5py
import numpy as np

# Force UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def open_h5(p: Path) -> h5py.File:
    try:
        return h5py.File(p, "r")
    except OSError:
        return h5py.File(p, "r", libver="latest", swmr=True)


def ns_to_dt(ns: int) -> str:
    if ns == 0:
        return "N/A"
    try:
        return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    except (ValueError, OSError):
        return f"raw={ns}"


def classify(name: str) -> str:
    if "EQDD1" in name and "uint32" in name:
        return "EQDD1-uint32"
    if "EQDD1" in name and "uint64" in name:
        return "EQDD1-uint64"
    if "EQDD2" in name and "uint32" in name:
        return "EQDD2-uint32"
    if "EQDD2" in name and "uint64" in name:
        return "EQDD2-uint64"
    if "PS-DAQ" in name and "Processed" in name and "Writer_0" in name:
        return "PS-DAQ-Proc-0"
    if "PS-DAQ" in name and "Processed" in name and "Writer_1" in name:
        return "PS-DAQ-Proc-1"
    if "PS-DAQ" in name and "Writer_0" in name:
        return "PS-DAQ-Raw-0"
    if "PS-DAQ" in name and "Writer_1" in name:
        return "PS-DAQ-Raw-1"
    return "UNKNOWN"


def main() -> None:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    files = sorted(base.glob("*.h5"))
    if not files:
        print(f"No .h5 files found in {base}")
        return

    print("=" * 100)
    print(f"DEEP ANALYSIS  --  {base}  --  {len(files)} files")
    print("=" * 100)

    all_channels: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    all_sampling_rates: dict[str, set[float]] = defaultdict(set)
    all_time_ranges: dict[str, tuple[int | None, int | None, float]] = {}
    family_payload_stats: dict[str, list[dict]] = defaultdict(list)

    for idx, p in enumerate(files, 1):
        name = p.name
        size_mb = p.stat().st_size / 1e6
        family = classify(name)

        print(f"\n{'-'*90}")
        print(f"[{idx}/{len(files)}] {name}")
        sys.stdout.flush()

        with open_h5(p) as f:
            ds_keys = sorted(k for k in f.keys() if k.startswith("DataStream_"))
            n_streams = len(ds_keys)
            file_min_ts: int | None = None
            file_max_ts: int | None = None
            total_samples = 0
            total_blocks = 0

            for ds_name in ds_keys:
                ds = f[ds_name]

                # channels_info
                if "channels_info" in ds:
                    ci = ds["channels_info"][:]
                    for row in ci:
                        pv = row["pv_name"].decode("utf-8", errors="replace").strip("\x00").strip()
                        lbl = row["label"].decode("utf-8", errors="replace").strip("\x00").strip()
                        unit = row["stream_unit"].decode("utf-8", errors="replace").strip("\x00").strip()
                        all_channels[family].add((pv, lbl, unit))

                # block_headers
                if "block_headers" in ds and ds["block_headers"].shape[0] > 0:
                    bh = ds["block_headers"][:]
                    total_blocks += len(bh)
                    ts_arr = bh["timestamp"]
                    samp_arr = bh["size_samples"]
                    sr_arr = bh["sampling_rate"]
                    total_samples += int(np.sum(samp_arr))
                    all_sampling_rates[family].update(np.unique(sr_arr).tolist())
                    mask = ts_arr > 0
                    if np.any(mask):
                        ts_min = int(np.min(ts_arr[mask]))
                        ts_max = int(np.max(ts_arr))
                        if file_min_ts is None or ts_min < file_min_ts:
                            file_min_ts = ts_min
                        if file_max_ts is None or ts_max > file_max_ts:
                            file_max_ts = ts_max

                # payloads
                if "payloads" in ds and ds["payloads"].shape[0] > 0:
                    pay = ds["payloads"][:]
                    if "avg" in pay.dtype.names:
                        avg_vals = pay["avg"]
                        valid = avg_vals[np.isfinite(avg_vals)]
                        if len(valid) > 0:
                            family_payload_stats[family].append(
                                {
                                    "stream": ds_name,
                                    "file": name,
                                    "mean": float(np.mean(valid)),
                                    "std": float(np.std(valid)),
                                    "min": float(np.min(valid)),
                                    "max": float(np.max(valid)),
                                    "count": len(valid),
                                }
                            )

            # dynamic attributes
            dyn_attrs: dict[str, str] = {}
            if "dynamic attributes" in f:
                da = f["dynamic attributes"]
                if "user_attributes" in da and da["user_attributes"].shape[0] > 0:
                    ua = da["user_attributes"][:]
                    for row in ua:
                        aname = row["name"].decode("utf-8", errors="replace").strip("\x00").strip()
                        aval = row["value"].decode("utf-8", errors="replace").strip("\x00").strip()
                        dyn_attrs[aname] = aval

            duration_s = (
                (file_max_ts - file_min_ts) / 1e9
                if file_min_ts and file_max_ts
                else 0
            )
            all_time_ranges[name] = (file_min_ts, file_max_ts, duration_s)

            print(f"  Family: {family} | Size: {size_mb:.1f} MB | Streams: {n_streams}")
            print(f"  Blocks: {total_blocks:,} | Samples: {total_samples:,}")
            print(
                f"  Time: {ns_to_dt(file_min_ts or 0)} -> "
                f"{ns_to_dt(file_max_ts or 0)} ({duration_s:.1f}s)"
            )
            if dyn_attrs:
                print(f"  Dyn attrs: {dyn_attrs}")

    # ── Cross-file summary ──
    print("\n" + "=" * 100)
    print("CROSS-FILE SUMMARY")
    print("=" * 100)

    print("\n-- CHANNEL INVENTORY BY FAMILY --")
    for fam in sorted(all_channels):
        chans = sorted(all_channels[fam])
        print(f"\n  [{fam}] ({len(chans)} channels):")
        for pv, lbl, unit in chans[:50]:
            print(f"    PV: {pv:60s}  label: {lbl:30s}  unit: {unit}")
        if len(chans) > 50:
            print(f"    ... and {len(chans) - 50} more")

    print("\n-- SAMPLING RATES BY FAMILY --")
    for fam in sorted(all_sampling_rates):
        rates = sorted(all_sampling_rates[fam])
        print(f"  [{fam}]: {rates} Hz")

    print("\n-- TIME COVERAGE --")
    global_min: int | None = None
    global_max: int | None = None
    for name, (tmin, tmax, dur) in sorted(all_time_ranges.items()):
        if tmin and (global_min is None or tmin < global_min):
            global_min = tmin
        if tmax and (global_max is None or tmax > global_max):
            global_max = tmax
        print(f"  {name[:70]:70s}  dur={dur:8.1f}s")
    if global_min and global_max:
        span = (global_max - global_min) / 1e9
        print(f"\n  GLOBAL: {ns_to_dt(global_min)} -> {ns_to_dt(global_max)} ({span:.1f}s)")

    print("\n-- PAYLOAD STATISTICS --")
    for fam in sorted(family_payload_stats):
        entries = family_payload_stats[fam]
        means = [e["mean"] for e in entries]
        mins = [e["min"] for e in entries]
        maxs = [e["max"] for e in entries]
        print(f"  [{fam}] streams: {len(entries)}")
        print(
            f"    avg(mean): {np.mean(means):.4f}  "
            f"range: [{min(means):.4f}, {max(means):.4f}]"
        )
        print(f"    global min: {min(mins):.4f}  global max: {max(maxs):.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
