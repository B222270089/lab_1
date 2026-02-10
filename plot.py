import csv
import math
import os
import platform
import subprocess
import ctypes
from pathlib import Path
import matplotlib.pyplot as plt

# ----------------------------
# Workloads and thread axis
# ----------------------------
WORKLOADS = ["sum", "transform", "matmul", "matmulT"]
IMPLS = ["threads", "openmp"]
MAX_T = 15
TICKS = list(range(1, MAX_T + 1))

# ----------------------------
# Expected executables (optional but preferred)
# ----------------------------
EXES = ["sum.exe", "transform.exe", "matmul.exe", "matmulT.exe"]

# ----------------------------
# State snapshot files
# ----------------------------
BAT_CSV = "results_summary_battery.csv"
PLUG_CSV = "results_summary_plugged.csv"

# ----------------------------
# Colors
# Battery: red shades; Plugged: green shades
# ----------------------------
COL = {
    "battery_threads": "#b22222",
    "battery_openmp":  "#ff7f7f",
    "plugged_threads": "#006400",
    "plugged_openmp":  "#66c266",
    "ideal":           "#444444",
    "limit":           "#888888",
}

# ----------------------------
# Power state (Windows API)
# ----------------------------
class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),  # 0=offline, 1=online, 255=unknown
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    ]

def power_state():
    try:
        s = SYSTEM_POWER_STATUS()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        if not ok:
            return "unknown"
        if s.ACLineStatus == 1:
            return "plugged"
        if s.ACLineStatus == 0:
            return "battery"
        return "unknown"
    except Exception:
        return "unknown"

# ----------------------------
# CPU info (wmic -> powershell CIM -> platform)
# ----------------------------
def _run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return ""

def cpu_name():
    out = _run(["wmic", "cpu", "get", "name"])
    if out:
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip().lower() != "name"]
        if lines:
            return lines[0]
    out = _run(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Processor | Select -First 1 -ExpandProperty Name)"])
    s = out.strip()
    return s if s else f"{platform.system()} {platform.release()}"

def cpu_cores_threads_l2l3():
    cores = "?"
    logical = "?"
    l2 = "?"
    l3 = "?"

    out = _run(["wmic", "cpu", "get", "NumberOfCores,NumberOfLogicalProcessors,L2CacheSize,L3CacheSize"])
    if out:
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() and "NumberOfCores" not in ln]
        if lines:
            parts = lines[0].split()
            if len(parts) >= 4:
                return parts[0], parts[1], parts[2], parts[3]

    out = _run(["powershell", "-NoProfile", "-Command",
                "$p=Get-CimInstance Win32_Processor | Select -First 1; "
                "Write-Output $p.NumberOfCores; Write-Output $p.NumberOfLogicalProcessors; "
                "Write-Output $p.L2CacheSize; Write-Output $p.L3CacheSize"])
    if out:
        lines = [x.strip() for x in out.splitlines() if x.strip()]
        if len(lines) >= 4:
            return lines[0], lines[1], lines[2], lines[3]

    return cores, logical, l2, l3

def safe_int(x, default=None):
    try:
        return int(str(x).strip())
    except Exception:
        return default

def hw_block_text(state):
    cpu = cpu_name()
    cores, logical, l2, l3 = cpu_cores_threads_l2l3()
    pwr = "Battery" if state == "battery" else ("Plugged-in" if state == "plugged" else "Unknown")
    return (
        f"CPU: {cpu}\n"
        f"Cores / Threads: {cores} / {logical}\n"
        f"L2 / L3 Cache: {l2} KB / {l3} KB\n"
        f"Power: {pwr}"
    ), cores, logical

# ----------------------------
# Run EXEs (to generate fresh results)
# ----------------------------
def run_exes_if_present():
    # Runs all EXEs that exist; does not fail if some are missing.
    # If an exe exists and returns nonzero -> fails (data would be unreliable).
    for exe in EXES:
        p = Path(exe)
        if not p.exists():
            continue
        r = subprocess.run([str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{exe} ажиллахгүй байна:\n{r.stdout}")

# ----------------------------
# Locate a summary CSV usable for plotting
# Priority:
# 1) results_summary.csv (if exists)
# 2) any *_summary*.csv newest
# 3) If only per-workload CSV exists: build a temporary summary (impl,threads,time_ms)
#    NOTE: this fallback requires those CSVs to exist (sum_results.csv etc).
# ----------------------------
def newest_file(glob_pattern):
    files = list(Path(".").glob(glob_pattern))
    files = [f for f in files if f.is_file()]
    if not files:
        return None
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return files[0]

def pick_summary_csv():
    p = Path("results_summary.csv")
    if p.exists():
        return p
    # fallback: any summary-like csv
    q = newest_file("*summary*.csv")
    return q

# ----------------------------
# Read summary CSV
# Requires columns: workload, impl, threads, speedup, efficiency
# ----------------------------
def clamp01(v):
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v

def load_summary(path):
    data = {w: {i: {} for i in IMPLS} for w in WORKLOADS}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        # Validate required columns
        need = {"workload", "impl", "threads", "speedup", "efficiency"}
        if not need.issubset(set(r.fieldnames or [])):
            raise RuntimeError(f"{path} багана дутуу байна. Шаардлагатай: {sorted(list(need))}")
        for row in r:
            w = row["workload"].strip()
            impl = row["impl"].strip()
            if w not in data or impl not in IMPLS:
                continue
            t = int(row["threads"])
            sp = float(row["speedup"])
            ef = clamp01(float(row["efficiency"]))  # prevent >1.0 display
            data[w][impl][t] = (sp, ef)
    return data

def series(data, w, impl, idx):
    y = []
    for t in TICKS:
        v = data[w][impl].get(t)
        y.append(v[idx] if v is not None else math.nan)
    return y

def finite(vals):
    return [v for v in vals if math.isfinite(v)]

# ----------------------------
# Explanations (2 lines Mongolian)
# ----------------------------
def expl_normal(w, logical_threads):
    lt = logical_threads if (logical_threads is not None and logical_threads > 0) else 8
    if w == "sum":
        return "SUM нь ихэвчлэн memory bandwidth-д хязгаарлагддаг тул өсөлт хурдан ханана.\n" \
               f"{lt} thread орчимд overhead нэмэгдэж efficiency буурдаг."
    if w == "transform":
        return "TRANSFORM нь тооцоолол+санах ой холимог тул эхэндээ сайн өснө.\n" \
               f"{lt} thread-с хойш scheduling/overhead өсөж өсөлт удааширна."
    if w == "matmul":
        return "MATMUL нь compute-heavy боловч cache/memory-н нөлөөгөөр өсөлт төгс шугаман биш.\n" \
               f"{lt} thread-с цааш contention нэмэгдэж efficiency буурна."
    if w == "matmulT":
        return "MATMULT (Bt) нь locality сайжруулж, зарим үед илүү тогтвортой өсөлт өгч болно.\n" \
               f"Гэхдээ {lt} thread орчимд hardware хязгаар хэвээр."
    return "Thread нэмэгдэхэд эхэндээ өсөөд, дараа нь hardware хязгаар гарч ханана.\n" \
           f"{lt} thread-с хойш overhead давамгайлна."

def expl_compare(w):
    return "Battery үед CPU power/давтамж ихэвчлэн хязгаарлагддаг тул ханалт эрт үүсч болно.\n" \
           "Plugged-in үед давтамж тогтвортой тул Speed/Efficiency илүү сайн гарах хандлагатай."

# ----------------------------
# Plot helpers: legends OUTSIDE on right; single HW block
# ----------------------------
def autoscale_speed(ax, y_all):
    vals = finite(y_all)
    if not vals:
        ax.set_ylim(0, 1.0)
        return
    ymax = max(vals)
    ax.set_ylim(0, max(1.5, ymax * 1.12))

def add_limit_lines(ax, cores, logical):
    c = safe_int(cores, None)
    l = safe_int(logical, None)
    if c is not None and 1 <= c <= MAX_T:
        ax.axvline(c, linestyle=":", alpha=0.85, color=COL["limit"], linewidth=1.1)
    if l is not None and 1 <= l <= MAX_T:
        ax.axvline(l, linestyle=":", alpha=0.85, color=COL["limit"], linewidth=1.1)

def legend_outside_right(ax):
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0, fontsize=9)

# ----------------------------
# Plot per state
# ----------------------------
def plot_state(summary_csv, state):
    d = load_summary(summary_csv)
    hw_text, cores, logical_s = hw_block_text(state)
    logical = safe_int(logical_s, 8)

    if state == "battery":
        c_thr = COL["battery_threads"]
        c_omp = COL["battery_openmp"]
    elif state == "plugged":
        c_thr = COL["plugged_threads"]
        c_omp = COL["plugged_openmp"]
    else:
        c_thr = "#1f77b4"
        c_omp = "#9ecae1"

    for w in WORKLOADS:
        # reserve right margin for legends
        fig = plt.figure(figsize=(13.8, 8.0))
        fig.subplots_adjust(left=0.07, right=0.80, top=0.94, bottom=0.08, hspace=0.55)

        gs = fig.add_gridspec(3, 1, height_ratios=[3.6, 1.25, 3.6])

        ax_speed = fig.add_subplot(gs[0, 0])
        ax_mid = fig.add_subplot(gs[1, 0]); ax_mid.axis("off")
        ax_eff = fig.add_subplot(gs[2, 0])

        # Speed
        y_thr_sp = series(d, w, "threads", 0)
        y_omp_sp = series(d, w, "openmp", 0)
        ax_speed.plot(TICKS, y_thr_sp, marker="o", label="threads", color=c_thr)
        ax_speed.plot(TICKS, y_omp_sp, marker="o", label="OpenMP", color=c_omp)
        ax_speed.plot(TICKS, TICKS, linestyle="--", label="Ideal (S=T)", alpha=0.6, color=COL["ideal"])
        add_limit_lines(ax_speed, cores, logical_s)

        ax_speed.set_title(f"{w}: Speed [{state}]")
        ax_speed.set_xlabel("Threads (1–15)")
        ax_speed.set_ylabel("Speed (T1 / Tn)")
        ax_speed.set_xticks(TICKS)
        ax_speed.grid(True, linestyle=":")
        autoscale_speed(ax_speed, y_thr_sp + y_omp_sp)
        legend_outside_right(ax_speed)

        # Efficiency
        y_thr_ef = series(d, w, "threads", 1)
        y_omp_ef = series(d, w, "openmp", 1)
        ax_eff.plot(TICKS, y_thr_ef, marker="o", label="threads", color=c_thr)
        ax_eff.plot(TICKS, y_omp_ef, marker="o", label="OpenMP", color=c_omp)
        ax_eff.plot(TICKS, [1.0] * len(TICKS), linestyle="--", label="Ideal (E=1)", alpha=0.6, color=COL["ideal"])
        add_limit_lines(ax_eff, cores, logical_s)

        ax_eff.set_title(f"{w}: Efficiency [{state}]")
        ax_eff.set_xlabel("Threads (1–15)")
        ax_eff.set_ylabel("Efficiency")
        ax_eff.set_xticks(TICKS)
        ax_eff.set_ylim(0.0, 1.0)
        ax_eff.grid(True, linestyle=":")
        legend_outside_right(ax_eff)

        # Middle band: left explanation, right hardware (single block)
        ax_mid.text(0.01, 0.5, expl_normal(w, logical), ha="left", va="center", fontsize=10)
        ax_mid.text(0.99, 0.5, hw_text, ha="right", va="center", fontsize=10)

        fig.savefig(f"{w}_{state}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

# ----------------------------
# Plot compare (requires BOTH snapshots)
# Always draws BOTH red and green, even if values overlap:
#   Battery = dashed, Plugged = solid
# ----------------------------
def plot_compare(bat_csv, plug_csv):
    batt = load_summary(bat_csv)
    plug = load_summary(plug_csv)

    # show ONE hardware block only (requirement)
    hw_text, cores, logical_s = hw_block_text("plugged")
    logical = safe_int(logical_s, 8)

    for w in WORKLOADS:
        fig = plt.figure(figsize=(13.8, 8.0))
        fig.subplots_adjust(left=0.07, right=0.80, top=0.94, bottom=0.08, hspace=0.55)

        gs = fig.add_gridspec(3, 1, height_ratios=[3.6, 1.35, 3.6])
        ax_speed = fig.add_subplot(gs[0, 0])
        ax_mid = fig.add_subplot(gs[1, 0]); ax_mid.axis("off")
        ax_eff = fig.add_subplot(gs[2, 0])

        # Speed overlay
        b_thr = series(batt, w, "threads", 0)
        b_omp = series(batt, w, "openmp", 0)
        p_thr = series(plug, w, "threads", 0)
        p_omp = series(plug, w, "openmp", 0)

        ax_speed.plot(TICKS, b_thr, marker="o", linestyle="--",
                      label="threads (Battery)", color=COL["battery_threads"])
        ax_speed.plot(TICKS, b_omp, marker="o", linestyle="--",
                      label="OpenMP (Battery)", color=COL["battery_openmp"])
        ax_speed.plot(TICKS, p_thr, marker="o", linestyle="-",
                      label="threads (Plugged-in)", color=COL["plugged_threads"])
        ax_speed.plot(TICKS, p_omp, marker="o", linestyle="-",
                      label="OpenMP (Plugged-in)", color=COL["plugged_openmp"])
        ax_speed.plot(TICKS, TICKS, linestyle="--",
                      label="Ideal (S=T)", alpha=0.6, color=COL["ideal"])

        add_limit_lines(ax_speed, cores, logical_s)

        ax_speed.set_title(f"{w}: Speed (Battery vs Plugged-in)")
        ax_speed.set_xlabel("Threads (1–15)")
        ax_speed.set_ylabel("Speed (T1 / Tn)")
        ax_speed.set_xticks(TICKS)
        ax_speed.grid(True, linestyle=":")
        autoscale_speed(ax_speed, b_thr + b_omp + p_thr + p_omp)
        legend_outside_right(ax_speed)

        # Efficiency overlay
        b_thr_e = series(batt, w, "threads", 1)
        b_omp_e = series(batt, w, "openmp", 1)
        p_thr_e = series(plug, w, "threads", 1)
        p_omp_e = series(plug, w, "openmp", 1)

        ax_eff.plot(TICKS, b_thr_e, marker="o", linestyle="--",
                    label="threads (Battery)", color=COL["battery_threads"])
        ax_eff.plot(TICKS, b_omp_e, marker="o", linestyle="--",
                    label="OpenMP (Battery)", color=COL["battery_openmp"])
        ax_eff.plot(TICKS, p_thr_e, marker="o", linestyle="-",
                    label="threads (Plugged-in)", color=COL["plugged_threads"])
        ax_eff.plot(TICKS, p_omp_e, marker="o", linestyle="-",
                    label="OpenMP (Plugged-in)", color=COL["plugged_openmp"])
        ax_eff.plot(TICKS, [1.0] * len(TICKS), linestyle="--",
                    label="Ideal (E=1)", alpha=0.6, color=COL["ideal"])

        add_limit_lines(ax_eff, cores, logical_s)

        ax_eff.set_title(f"{w}: Efficiency (Battery vs Plugged-in)")
        ax_eff.set_xlabel("Threads (1–15)")
        ax_eff.set_ylabel("Efficiency")
        ax_eff.set_xticks(TICKS)
        ax_eff.set_ylim(0.0, 1.0)
        ax_eff.grid(True, linestyle=":")
        legend_outside_right(ax_eff)

        # Middle band: compare explanation + single HW block
        ax_mid.text(0.01, 0.5, expl_compare(w), ha="left", va="center", fontsize=10)
        ax_mid.text(0.99, 0.5, hw_text, ha="right", va="center", fontsize=10)

        fig.savefig(f"{w}_compare.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

# ----------------------------
# Main
# ----------------------------
def main():
    state = power_state()  # battery / plugged / unknown

    # 1) Run benchmarks to (re)generate results_summary.csv (if your EXEs do that)
    run_exes_if_present()

    # 2) Find a usable summary file
    summary_path = pick_summary_csv()
    if summary_path is None or not summary_path.exists():
        raise RuntimeError("Summary CSV олдсонгүй. results_summary.csv үүсэж байгаа эсэхийг шалга.")

    # 3) Snapshot the summary into per-state CSV (overwrite)
    if state == "battery":
        snap = Path(BAT_CSV)
    elif state == "plugged":
        snap = Path(PLUG_CSV)
    else:
        snap = Path("results_summary_unknown.csv")

    snap.write_bytes(summary_path.read_bytes())

    # 4) Plot this state PNGs
    plot_state(str(snap), state)

    # 5) If both state snapshots exist, create compare PNGs
    if Path(BAT_CSV).exists() and Path(PLUG_CSV).exists():
        # requirement: “if both types of pngs are there”
        # more reliable trigger: both CSVs exist -> compare always generated
        plot_compare(BAT_CSV, PLUG_CSV)

    print("CSV болон PNG файлууд үүссэн/шинэчлэгдсэн.")

if __name__ == "__main__":
    main()
