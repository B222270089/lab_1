import csv
import math
import os
import platform
import subprocess
import ctypes
from pathlib import Path
import matplotlib.pyplot as plt

WORKLOADS = ["sum", "transform", "matmul", "matmulT"]
IMPLS = ["threads", "openmp"]
MAX_T = 15
TICKS = list(range(1, MAX_T + 1))

EXES_WIN = ["sum.exe", "transform.exe", "matmul.exe", "matmulT.exe"]
EXES_LINUX = ["./sum", "./transform", "./matmul", "./matmulT"]

BAT_CSV = "results_summary_battery.csv"
PLUG_CSV = "results_summary_plugged.csv"

COL = {
    "battery_threads": "#b22222",
    "battery_openmp":  "#ff7f7f",
    "plugged_threads": "#006400",
    "plugged_openmp":  "#66c266",
    "ideal":           "#444444",
    "limit":           "#888888",
}

class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    ]

def _run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return ""

def power_state():
    forced = os.getenv("FORCE_STATE", "").strip().lower()
    if forced in ("battery", "plugged"):
        return forced

    base = Path("/sys/class/power_supply")
    if base.exists():
        candidates = []
        candidates += list(base.glob("AC*/online"))
        candidates += list(base.glob("ACAD*/online"))
        candidates += list(base.glob("ADP*/online"))
        candidates += list(base.glob("Mains*/online"))
        candidates += list(base.glob("*/online"))
        seen = set()
        for f in candidates:
            if f in seen:
                continue
            seen.add(f)
            try:
                v = f.read_text().strip()
                if v == "1":
                    return "plugged"
                if v == "0":
                    return "battery"
            except Exception:
                pass

    try:
        s = SYSTEM_POWER_STATUS()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        if ok:
            if s.ACLineStatus == 1:
                return "plugged"
            if s.ACLineStatus == 0:
                return "battery"
    except Exception:
        pass

    return "unknown"

def cpu_name():
    try:
        txt = Path("/proc/cpuinfo").read_text(errors="ignore")
        for line in txt.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass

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
    out = _run(["lscpu"])
    if out:
        vals = {}
        for ln in out.splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                vals[k.strip().lower()] = v.strip()
        logical = vals.get("cpu(s)", "?")
        cps = vals.get("core(s) per socket", None)
        socks = vals.get("socket(s)", None)
        cores = "?"
        if cps and socks:
            try:
                cores = str(int(cps) * int(socks))
            except Exception:
                cores = cps
        l2 = vals.get("l2 cache", "?")
        l3 = vals.get("l3 cache", "?")
        return cores, logical, l2, l3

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

    return "?", "?", "?", "?"

def safe_int(x, default=None):
    try:
        return int(str(x).strip())
    except Exception:
        return default

def hw_block_text(state):
    cpu = cpu_name()
    cores, logical, l2, l3 = cpu_cores_threads_l2l3()
    pwr = "Battery" if state == "battery" else ("Plugged-in" if state == "plugged" else "Unknown")
    l2s = f"{l2} KB" if (str(l2).isdigit()) else str(l2)
    l3s = f"{l3} KB" if (str(l3).isdigit()) else str(l3)
    return (
        f"CPU: {cpu}\n"
        f"Cores / Threads: {cores} / {logical}\n"
        f"L2 / L3 Cache: {l2s} / {l3s}\n"
        f"Power: {pwr}"
    ), cores, logical

def run_exes_if_present():
    exes = EXES_WIN if platform.system().lower().startswith("win") else EXES_LINUX
    for exe in exes:
        p = Path(exe)
        if not p.exists():
            continue
        r = subprocess.run([str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{exe} failed:\n{r.stdout}")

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
        need = {"workload", "impl", "threads", "speedup", "efficiency"}
        if not need.issubset(set(r.fieldnames or [])):
            raise RuntimeError(f"{path} missing columns: {sorted(list(need))}")
        for row in r:
            w = row["workload"].strip()
            impl = row["impl"].strip()
            if w not in data or impl not in IMPLS:
                continue
            t = int(row["threads"])
            sp = float(row["speedup"])
            ef = clamp01(float(row["efficiency"]))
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

def expl_compare(_w):
    return "Battery үед CPU power/давтамж ихэвчлэн хязгаарлагддаг тул ханалт эрт үүсч болно.\n" \
           "Plugged-in үед давтамж тогтвортой тул Speed/Efficiency илүү сайн гарах хандлагатай."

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
        fig = plt.figure(figsize=(13.8, 8.0))
        fig.subplots_adjust(left=0.07, right=0.80, top=0.94, bottom=0.08, hspace=0.55)
        gs = fig.add_gridspec(3, 1, height_ratios=[3.6, 1.25, 3.6])

        ax_speed = fig.add_subplot(gs[0, 0])
        ax_mid = fig.add_subplot(gs[1, 0]); ax_mid.axis("off")
        ax_eff = fig.add_subplot(gs[2, 0])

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

        ax_mid.text(0.01, 0.5, expl_normal(w, logical), ha="left", va="center", fontsize=10)
        ax_mid.text(0.99, 0.5, hw_text, ha="right", va="center", fontsize=10)

        fig.savefig(f"{w}_{state}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

def plot_compare(bat_csv, plug_csv):
    batt = load_summary(bat_csv)
    plug = load_summary(plug_csv)
    hw_text, cores, logical_s = hw_block_text("plugged")

    for w in WORKLOADS:
        fig = plt.figure(figsize=(13.8, 8.0))
        fig.subplots_adjust(left=0.07, right=0.80, top=0.94, bottom=0.08, hspace=0.55)
        gs = fig.add_gridspec(3, 1, height_ratios=[3.6, 1.35, 3.6])

        ax_speed = fig.add_subplot(gs[0, 0])
        ax_mid = fig.add_subplot(gs[1, 0]); ax_mid.axis("off")
        ax_eff = fig.add_subplot(gs[2, 0])

        b_thr = series(batt, w, "threads", 0)
        b_omp = series(batt, w, "openmp", 0)
        p_thr = series(plug, w, "threads", 0)
        p_omp = series(plug, w, "openmp", 0)

        ax_speed.plot(TICKS, b_thr, marker="o", linestyle="--", label="threads (Battery)", color=COL["battery_threads"])
        ax_speed.plot(TICKS, b_omp, marker="o", linestyle="--", label="OpenMP (Battery)", color=COL["battery_openmp"])
        ax_speed.plot(TICKS, p_thr, marker="o", linestyle="-", label="threads (Plugged-in)", color=COL["plugged_threads"])
        ax_speed.plot(TICKS, p_omp, marker="o", linestyle="-", label="OpenMP (Plugged-in)", color=COL["plugged_openmp"])
        ax_speed.plot(TICKS, TICKS, linestyle="--", label="Ideal (S=T)", alpha=0.6, color=COL["ideal"])
        add_limit_lines(ax_speed, cores, logical_s)
        ax_speed.set_title(f"{w}: Speed (Battery vs Plugged-in)")
        ax_speed.set_xlabel("Threads (1–15)")
        ax_speed.set_ylabel("Speed (T1 / Tn)")
        ax_speed.set_xticks(TICKS)
        ax_speed.grid(True, linestyle=":")
        autoscale_speed(ax_speed, b_thr + b_omp + p_thr + p_omp)
        legend_outside_right(ax_speed)

        b_thr_e = series(batt, w, "threads", 1)
        b_omp_e = series(batt, w, "openmp", 1)
        p_thr_e = series(plug, w, "threads", 1)
        p_omp_e = series(plug, w, "openmp", 1)

        ax_eff.plot(TICKS, b_thr_e, marker="o", linestyle="--", label="threads (Battery)", color=COL["battery_threads"])
        ax_eff.plot(TICKS, b_omp_e, marker="o", linestyle="--", label="OpenMP (Battery)", color=COL["battery_openmp"])
        ax_eff.plot(TICKS, p_thr_e, marker="o", linestyle="-", label="threads (Plugged-in)", color=COL["plugged_threads"])
        ax_eff.plot(TICKS, p_omp_e, marker="o", linestyle="-", label="OpenMP (Plugged-in)", color=COL["plugged_openmp"])
        ax_eff.plot(TICKS, [1.0] * len(TICKS), linestyle="--", label="Ideal (E=1)", alpha=0.6, color=COL["ideal"])
        add_limit_lines(ax_eff, cores, logical_s)
        ax_eff.set_title(f"{w}: Efficiency (Battery vs Plugged-in)")
        ax_eff.set_xlabel("Threads (1–15)")
        ax_eff.set_ylabel("Efficiency")
        ax_eff.set_xticks(TICKS)
        ax_eff.set_ylim(0.0, 1.0)
        ax_eff.grid(True, linestyle=":")
        legend_outside_right(ax_eff)

        ax_mid.text(0.01, 0.5, expl_compare(w), ha="left", va="center", fontsize=10)
        ax_mid.text(0.99, 0.5, hw_text, ha="right", va="center", fontsize=10)

        fig.savefig(f"{w}_compare.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

def main():
    state = power_state()

    summary_path = Path("results_summary.csv")
    if not summary_path.exists():
        run_exes_if_present()

    if not summary_path.exists():
        raise RuntimeError("results_summary.csv not found")

    if state == "battery":
        snap = Path(BAT_CSV)
    elif state == "plugged":
        snap = Path(PLUG_CSV)
    else:
        snap = Path("results_summary_unknown.csv")

    snap.write_bytes(summary_path.read_bytes())
    plot_state(str(snap), state)

    if Path(BAT_CSV).exists() and Path(PLUG_CSV).exists():
        plot_compare(BAT_CSV, PLUG_CSV)

if __name__ == "__main__":
    main()