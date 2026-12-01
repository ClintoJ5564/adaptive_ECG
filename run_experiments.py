"""Tune on validation, run paired tests, and plot from saved evidence."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baseline import lms
from src.data import generate
from src.modified import nlms


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def scores(clean, measured, cleaned):
    """Return RMSE (mV), output SNR and SNR gain (dB) against clean truth."""
    mse = np.mean((cleaned - clean) ** 2)
    if not np.isfinite(mse):
        return np.inf, -np.inf, -np.inf
    return (float(np.sqrt(mse)),
            float(10 * np.log10(np.mean(clean ** 2) / mse)),
            float(10 * np.log10(np.mean((measured - clean) ** 2) / mse)))


def apply(method, measured, reference, step, cfg):
    with np.errstate(over="ignore", invalid="ignore"):
        if method == "NLMS":
            return nlms(measured, reference, cfg["taps"], step, cfg["epsilon"])[0]
        return lms(measured, reference, cfg["taps"], step)[0]


def run(cfg, output):
    conditions = cfg["conditions"]
    grid = cfg["relative_grid"]
    nominal = cfg["nominal_energy"]
    validation = [
        generate(seed, cfg["fs"], cfg["seconds"], *settings)
        for name, settings in conditions.items() if name != "ecg_leakage"
        for seed in range(cfg["validation_start"], cfg["validation_start"] + cfg["validation_cases"])
    ]
    chosen, tuning = {}, []
    for method in ("LMS", "NLMS"):
        candidates = []
        for relative_step in grid:
            step = relative_step if method == "NLMS" else relative_step / nominal
            gains = [scores(s, d, apply(method, d, r, step, cfg))[2] for _, s, d, r in validation]
            score = float(np.mean(gains))
            candidates.append((score, step))
            tuning.append(dict(method=method, step=step, mean_gain_db=score,
                               nonfinite_cases=sum(not np.isfinite(gain) for gain in gains)))
        chosen[method] = max(candidates, key=lambda candidate: candidate[0])[1]
    chosen["Fixed-energy LMS"] = chosen["NLMS"] / (nominal + cfg["epsilon"])
    write_csv(output / "validation.csv", tuning)
    rows, traces = [], []
    for name, settings in conditions.items():
        condition_index = list(conditions).index(name)
        start = cfg["test_start"] + 100 * condition_index
        for seed in range(start, start + cfg["test_cases"]):
            t, s, d, r = generate(seed, cfg["fs"], cfg["seconds"], *settings)
            cleaned_by_method = {}
            methods = list(chosen)
            rotation = (seed - start) % len(methods)
            for method in methods[rotation:] + methods[:rotation]:
                step = chosen[method]
                cleaned = apply(method, d, r, step, cfg)  # warm-up
                times = []
                for _ in range(cfg["repeats"]):
                    start_time = perf_counter()
                    apply(method, d, r, step, cfg)
                    times.append(perf_counter() - start_time)
                rmse, snr, gain = scores(s, d, cleaned)
                half = len(t) // 2
                next_second = half + cfg["fs"]
                transient_gain = scores(s[half:next_second], d[half:next_second],
                                        cleaned[half:next_second])[2]
                late_gain = scores(s[-2 * cfg["fs"]:], d[-2 * cfg["fs"]:],
                                   cleaned[-2 * cfg["fs"]:])[2]
                # Least-squares projection onto clean morphology. Unity is ideal.
                clean_scale = float(cleaned @ s / (s @ s))
                rows.append(dict(condition=name, seed=seed, method=method, step=step,
                                 rmse_mv=rmse, output_snr_db=snr, gain_db=gain,
                                 post_switch_gain_db=transient_gain, late_gain_db=late_gain,
                                 clean_projection=clean_scale,
                                 runtime_ms=float(np.median(times) * 1000)))
                cleaned_by_method[method] = cleaned
            if seed == start:
                traces.extend(dict(condition=name, seed=seed, time_s=t[i], clean=s[i],
                                   measured=d[i], LMS=cleaned_by_method["LMS"][i],
                                   NLMS=cleaned_by_method["NLMS"][i])
                              for i in range(len(t)))
    write_csv(output / "cases.csv", rows)
    write_csv(output / "traces.csv", traces)
    cpu_file = Path("/proc/cpuinfo")
    cpu = next((line.partition(":")[2].strip() for line in cpu_file.read_text().splitlines()
                if line.startswith("model name")), platform.processor()) if cpu_file.exists() else platform.processor()
    info = dict(config=cfg, chosen_steps=chosen, python=platform.python_version(),
                numpy=np.__version__, matplotlib=matplotlib.__version__,
                platform=platform.platform(), cpu=cpu)
    (output / "run.json").write_text(json.dumps(info, indent=2) + "\n")


def summarize(output, cfg):
    cases = read_csv(output / "cases.csv")
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    rows = []
    for condition in cfg["conditions"]:
        subset = [row for row in cases if row["condition"] == condition]
        by_method = {method: {int(row["seed"]): row for row in subset if row["method"] == method}
                     for method in ("LMS", "NLMS", "Fixed-energy LMS")}
        seeds = sorted(by_method["NLMS"])

        def metric(method, name):
            return np.array([float(by_method[method][seed][name]) for seed in seeds])

        for comparator in ("LMS", "Fixed-energy LMS"):
            a, b = metric("NLMS", "gain_db"), metric(comparator, "gain_db")
            finite = np.isfinite(a) & np.isfinite(b)
            delta = (a[finite] - b[finite])
            if delta.size:
                index = rng.integers(0, delta.size, size=(cfg["bootstrap_draws"], delta.size))
                low, high = np.quantile(delta[index].mean(axis=1), [0.025, 0.975])
            else:
                low = high = np.nan
            record = dict(condition=condition, comparator=comparator, total_pairs=len(seeds),
                          finite_pairs=delta.size, nlms_failures=int((~np.isfinite(a)).sum()),
                          comparator_failures=int((~np.isfinite(b)).sum()),
                          paired_gain_db=float(delta.mean()) if delta.size else np.nan,
                          ci_low_db=low, ci_high_db=high)
            for label, method in (("nlms", "NLMS"), ("comparator", comparator)):
                for name in ("gain_db", "rmse_mv", "output_snr_db", "post_switch_gain_db",
                             "late_gain_db", "clean_projection", "runtime_ms"):
                    values = metric(method, name)
                    values = values[np.isfinite(values)]
                    record[f"{label}_{name}"] = float(np.median(values) if name == "runtime_ms"
                                                       else values.mean()) if values.size else np.nan
            rows.append(record)
    write_csv(output / "summary.csv", rows)


def plots(output, cfg):
    rows = read_csv(output / "summary.csv")
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(10, 4), layout="constrained")
    for ax, comparator, color in zip(axes, ("LMS", "Fixed-energy LMS"), ("#087f8c", "#a64b24")):
        group = [row for row in rows if row["comparator"] == comparator]
        mean = np.array([float(row["paired_gain_db"]) for row in group])
        bounds = np.array([[float(row[key]) for row in group] for key in ("ci_low_db", "ci_high_db")])
        ax.errorbar(np.arange(len(group)), mean, yerr=np.abs(bounds - mean),
                    fmt="o", capsize=4, color=color)
        ax.axhline(0, color="0.5", linewidth=1)
        ax.set_xticks(range(4), ["Stationary", "2× gain", "4× gain", "ECG leakage"], rotation=15)
        ax.set_title(f"NLMS vs {comparator}")
        ax.set_ylabel("Paired difference (dB)")
    axes[1].set_yscale("symlog", linthresh=10)
    axes[1].set_title("Normalization ablation (symmetric log axis)")
    fig.suptitle("Synthetic ECG · mean SNR gain difference and 95% paired bootstrap interval")
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    trace = read_csv(output / "traces.csv")
    for condition, filename, start in (("gain_4x", "example", cfg["seconds"] / 2 - 0.2),
                                       ("ecg_leakage", "stress", cfg["seconds"] - 1.8)):
        data = [row for row in trace if row["condition"] == condition
                and start <= float(row["time_s"]) < start + 1.65]
        fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(8, 5), layout="constrained")
        t = [float(row["time_s"]) for row in data]
        for ax, key in zip(axes, ("measured", "LMS", "NLMS")):
            ax.plot(t, [float(row["clean"]) for row in data], color="0.35", label="Clean truth")
            ax.plot(t, [float(row[key]) for row in data], color="#087f8c", alpha=0.8, label=key)
            ax.set_ylabel("mV")
            ax.legend(loc="upper right")
        axes[-1].set_xlabel("Time (s)")
        fig.suptitle(f"Synthetic {condition.replace('_', ' ')} · seed {data[0]['seed']}")
        fig.savefig(output / f"{filename}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.output or Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    run(config, output)
    summarize(output, config)
    plots(output, config)
    print(f"Results written to {output}")
