#!/usr/bin/env python
"""Draw the HCP-YA Task 5 summary figure (Fig. 6a) from demo Test results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

import numpy as np

_candidates = [os.environ.get("TASK5_PLOT_VENDOR"), "/data/cwang/task5_plot_vendor"]
_candidates += [str(parent / "vendor_matplotlib")
                for parent in Path(__file__).resolve().parents]
for _vendor in _candidates:
    if _vendor and (Path(_vendor) / "matplotlib").is_dir():
        if _vendor not in sys.path:
            sys.path.append(_vendor)
        break

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle

import tarfile
import tempfile
import urllib.request

try:
    from scipy.stats import ttest_rel
except Exception:  # pragma: no cover
    ttest_rel = None


MODELS = ("NeuroSTORM", "BAnD", "SwiFT", "BNT", "BrainGNN")
BAR_COLORS = ("#547178", "#626F31", "#643025", "#AC861F", "#99B3C0")
FEWSHOT_MODELS = ("NeuroSTORM", "BAnD", "BNT")
FEWSHOT_COLORS = {
    "NeuroSTORM": "#99B3C0",
    "BAnD": "#A03D38",
    "BNT": "#92BDA4",
}
FEWSHOT_LEGEND_ORDER = ("BNT", "BAnD", "NeuroSTORM")
FEWSHOT_BUDGETS = (10, 30, 50, 100)
STATE_CLASSES = (
    "EMOTION", "GAMBLING", "LANGUAGE", "MOTOR",
    "RELATIONAL", "SOCIAL", "WM",
)
STATE_LABELS = (
    "Emotion", "Gambling", "Language", "Motor",
    "Relational", "Social", "WM",
)
BAR_GROUPS = ("Overall",) + STATE_LABELS
FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT_SOURCES = (
    ("LiberationSans-Regular.ttf", "Regular"),
    ("LiberationSans-Bold.ttf", "Bold"),
    ("LiberationSans-Italic.ttf", "Italic"),
    ("LiberationSans-BoldItalic.ttf", "BoldItalic"),
)
FONT_ARCHIVES = (
    "https://github.com/liberationfonts/liberation-fonts/releases/download/"
    "2.1.5/liberation-fonts-ttf-2.1.5.tar.gz",
)
FONT_FAMILIES = ("Arial", "Liberation Sans")
FONT_FAMILY = "DejaVu Sans"


def installed_families():
    return {entry.name for entry in font_manager.fontManager.ttflist}


def local_font_files(directory: Path):
    return {
        name: directory / name
        for name, _ in FONT_SOURCES
        if (directory / name).is_file()
    }


def download_fonts(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in FONT_ARCHIVES:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            with tempfile.TemporaryDirectory() as temporary:
                temporary = Path(temporary)
                archive = temporary / "fonts.tar.gz"
                archive.write_bytes(payload)
                with tarfile.open(archive, "r:gz") as bundle:
                    for member in bundle.getmembers():
                        if not member.name.endswith(".ttf"):
                            continue
                        name = Path(member.name).name
                        if name not in {item[0] for item in FONT_SOURCES}:
                            continue
                        handle = bundle.extractfile(member)
                        if handle is None:
                            continue
                        (directory / name).write_bytes(handle.read())
        except Exception as error:  # noqa: BLE001
            errors.append(f"{url}: {error!r}")
            continue
        if local_font_files(directory):
            return local_font_files(directory)
    if errors:
        print("font download failed:", *errors, sep="\n  ", file=sys.stderr)
    return {}


def resolve_font_family(prefer_download: bool = True) -> str:
    families = installed_families()
    for family in FONT_FAMILIES:
        if family in families:
            return family
    cached = local_font_files(FONT_DIR)
    if not cached and prefer_download:
        cached = download_fonts(FONT_DIR)
    for path in cached.values():
        font_manager.fontManager.addfont(str(path))
    families = installed_families()
    for family in FONT_FAMILIES:
        if family in families:
            return family
    print(
        "WARNING: Arial/Liberation Sans unavailable; falling back to DejaVu Sans",
        file=sys.stderr,
    )
    return "DejaVu Sans"


def budget_number(text):
    match = re.search(r"(\d+)\s*pct", str(text))
    if not match:
        raise ValueError(f"Unrecognised budget label: {text!r}")
    return int(match.group(1))


def sample_stats(values):
    values = [float(value) for value in values]
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    sem = sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, sem


def load_groups(input_dir):
    groups = {}
    for path in sorted(input_dir.glob("*_*pct/metrics.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        model = summary["model"]
        budget = budget_number(summary["budget"])
        if model not in MODELS:
            continue
        key = (model, budget)
        if key in groups:
            raise ValueError(f"Duplicate group for {key}: {path}")
        seeds = sorted(summary.get("seeds", {}), key=int)
        if not seeds:
            raise ValueError(f"{path} contains no seeds")
        seed_values = {
            seed: float(summary["seeds"][seed]["test_acc"])
            for seed in seeds
        }
        values = [seed_values[seed] for seed in seeds]
        mean, sem = sample_stats(values)
        stored_mean = float(summary.get("test_mean", mean))
        stored_sd = float(summary.get("test_sd", 0.0))
        if abs(mean - stored_mean) > 0.01:
            raise ValueError(
                f"{path}: stored mean {stored_mean} disagrees with {mean:.4f}"
            )
        if len(values) > 1 and abs(
            sem * math.sqrt(len(values)) - stored_sd
        ) > 0.01:
            raise ValueError(
                f"{path}: stored SD {stored_sd} disagrees with "
                f"{sem * math.sqrt(len(values)):.4f}"
            )
        groups[key] = {
            "model": model,
            "budget": budget,
            "dir": path.parent,
            "seeds": seeds,
            "seed_values": seed_values,
            "values": values,
            "mean": mean,
            "sem": sem,
        }
    if not groups:
        raise FileNotFoundError(
            f"No <Model>_<budget>/metrics.json files found under {input_dir}"
        )
    return groups


def load_state_values(input_dir):
    state_values = {}
    for model in MODELS:
        path = input_dir / f"{model}_100pct" / "predictions.csv"
        if not path.is_file():
            continue
        per_seed = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                seed = row["seed"]
                target = int(row["target"])
                correct = int(row["correct"])
                if not 0 <= target < len(STATE_CLASSES):
                    continue
                bucket = per_seed.setdefault(
                    seed, [[0, 0] for _ in range(len(STATE_CLASSES))]
                )
                bucket[target][0] += correct
                bucket[target][1] += 1
        state_values[model] = {}
        for class_index in range(len(STATE_CLASSES)):
            seed_acc = {}
            for seed, bucket in per_seed.items():
                correct, total = bucket[class_index]
                if total:
                    seed_acc[seed] = correct / total * 100.0
            state_values[model][class_index] = seed_acc
    return state_values


def paired_p(values_a, values_b):
    if ttest_rel is None:
        return None
    keys = sorted(set(values_a) & set(values_b))
    if len(keys) < 2:
        return None
    array_a = np.asarray([values_a[key] for key in keys], dtype=float)
    array_b = np.asarray([values_b[key] for key in keys], dtype=float)
    if np.allclose(array_a, array_b):
        return 1.0
    try:
        return float(ttest_rel(array_a, array_b).pvalue)
    except Exception:
        return None


def p_annotation(p_value):
    if p_value is None or not math.isfinite(p_value):
        return ""
    p_value = float(p_value)
    if p_value < 0.001:
        stars = "***"
    elif p_value < 0.01:
        stars = "**"
    elif p_value < 0.05:
        stars = "*"
    else:
        stars = ""
    if p_value <= 0.0:
        mantissa, exponent = 0.0, 0
    else:
        exponent = int(math.floor(math.log10(p_value)))
        mantissa = round(p_value / (10.0 ** exponent), 2)
        if mantissa >= 10.0:
            mantissa, exponent = 1.0, exponent + 1
    return (
        f"{stars}$(P = {mantissa:.2f} "
        f"\\times 10^{{{exponent}}})$"
    )


def side_label(ax, label, width):
    ax.add_patch(Rectangle(
        (1, 0), width, 1, transform=ax.transAxes, clip_on=False,
        facecolor="#E5E5E5", edgecolor="black", linewidth=0.55, zorder=1,
    ))
    ax.text(
        1 + width / 2, 0.5, label, rotation=270,
        transform=ax.transAxes, ha="center", va="center",
        fontsize=11.5, zorder=2,
    )


def show_axes(ax, tick_size):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_visible(True)
        ax.spines[name].set_color("#222222")
        ax.spines[name].set_linewidth(0.65)
    ax.tick_params(axis="both", which="major", direction="out",
                   length=3.5, width=0.65, labelsize=tick_size, pad=4)


def build_bar_data(groups, state_values):
    data = {}
    for model in MODELS:
        group = groups.get((model, 100))
        if group is None:
            continue
        means = [group["mean"] / 100.0]
        sems = [group["sem"] / 100.0]
        seed_lists = [
            {seed: value / 100.0 for seed, value in group["seed_values"].items()}
        ]
        for class_index in range(len(STATE_CLASSES)):
            seed_acc = state_values.get(model, {}).get(class_index, {})
            if not seed_acc:
                means.append(math.nan)
                sems.append(0.0)
                seed_lists.append({})
                continue
            values = [seed_acc[seed] for seed in sorted(seed_acc)]
            mean, sem = sample_stats(values)
            means.append(mean / 100.0)
            sems.append(sem / 100.0)
            seed_lists.append({
                seed: value / 100.0 for seed, value in seed_acc.items()
            })
        data[model] = {"mean": means, "sem": sems, "seeds": seed_lists}
    return data


def draw_bar_panel(fig, ax, bar_data):
    models = [model for model in MODELS if model in bar_data]
    x = np.arange(len(BAR_GROUPS))
    bar_width = 0.158
    gap = 0.032
    step = bar_width + gap
    offsets = {}
    for index, model in enumerate(models):
        offsets[model] = (index - (len(models) - 1) / 2.0) * step

    for model in models:
        color = BAR_COLORS[MODELS.index(model)]
        values = np.asarray(bar_data[model]["mean"], dtype=float)
        errors = np.asarray(bar_data[model]["sem"], dtype=float)
        valid = np.isfinite(values)
        ax.bar(
            x[valid] + offsets[model], values[valid],
            width=bar_width, color=color, edgecolor="black",
            linewidth=0.45, zorder=2,
        )
        ax.errorbar(
            x[valid] + offsets[model], values[valid],
            yerr=errors[valid], fmt="none", ecolor="black",
            elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=3,
        )

    max_bracket = 0.0
    comparison_models = [
        model for model in ("BAnD", "SwiFT") if model in bar_data
    ]
    if "NeuroSTORM" in bar_data:
        for group_index in range(len(BAR_GROUPS)):
            last_y = None
            for model in comparison_models:
                if not math.isfinite(bar_data[model]["mean"][group_index]):
                    continue
                p_value = paired_p(
                    bar_data["NeuroSTORM"]["seeds"][group_index],
                    bar_data[model]["seeds"][group_index],
                )
                if p_value is None or not math.isfinite(p_value):
                    continue
                base = max(
                    bar_data["NeuroSTORM"]["mean"][group_index]
                    + bar_data["NeuroSTORM"]["sem"][group_index],
                    bar_data[model]["mean"][group_index]
                    + bar_data[model]["sem"][group_index],
                )
                if not math.isfinite(base):
                    continue
                y_value = base + 0.014
                if last_y is not None:
                    y_value = max(y_value, last_y + 0.062)
                x1 = group_index + offsets["NeuroSTORM"]
                x2 = group_index + offsets[model]
                ax.plot([x1, x2], [y_value, y_value], color="black",
                        linewidth=0.55, zorder=4)
                ax.plot([x1, x1], [y_value - 0.012, y_value],
                        color="black", linewidth=0.55, zorder=4)
                ax.plot([x2, x2], [y_value - 0.012, y_value],
                        color="black", linewidth=0.55, zorder=4)
                label = p_annotation(p_value)
                if label:
                    ax.text(
                        (x1 + x2) / 2.0, y_value + 0.008, label,
                        ha="center", va="bottom",
                        fontsize=7.0,
                    )
                last_y = y_value
            if last_y is not None:
                max_bracket = max(max_bracket, last_y)

    lows = [
        bar_data[model]["mean"][group_index]
        - bar_data[model]["sem"][group_index]
        for model in models
        for group_index in range(len(BAR_GROUPS))
        if math.isfinite(bar_data[model]["mean"][group_index])
    ]
    y_min = 0.6
    if lows and min(lows) < 0.6:
        y_min = max(0.0, math.floor(min(lows) * 10.0) / 10.0)
    top = max(1.0, max_bracket + 0.045)
    ax.set_ylim(y_min, top)
    y_ticks = [
        round(y_min + 0.1 * index, 1)
        for index in range(int(round((1.0 - y_min) / 0.1)) + 1)
    ]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{value:.1f}" for value in y_ticks], fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(BAR_GROUPS, fontsize=11.5)
    show_axes(ax, 10.5)
    side_label(ax, "tfMRI state classification", 0.0205)

    handles = [
        Patch(facecolor=BAR_COLORS[MODELS.index(model)],
              edgecolor="black", linewidth=0.45, label=model)
        for model in models
    ]
    fig.legend(
        handles=handles, labels=models,
        loc="upper left", bbox_to_anchor=(0.043, 0.913),
        ncol=len(models), frameon=False, fontsize=9.6,
        handlelength=0.8, handleheight=0.8,
        handletextpad=0.28, columnspacing=0.9,
        borderaxespad=0.0,
    )


def draw_fewshot_panel(fig, ax, groups):
    x_positions = list(range(len(FEWSHOT_BUDGETS)))
    all_means, all_sems = [], []
    for model in FEWSHOT_LEGEND_ORDER:
        xs, means, sems = [], [], []
        for budget in FEWSHOT_BUDGETS:
            group = groups.get((model, budget))
            if group is None:
                continue
            xs.append(FEWSHOT_BUDGETS.index(budget))
            means.append(group["mean"] / 100.0)
            sems.append(group["sem"] / 100.0)
        if not xs:
            continue
        color = FEWSHOT_COLORS[model]
        all_means.extend(means)
        all_sems.extend(sems)
        ax.plot(
            xs, means, color=color, linewidth=2.0,
            marker="o", markersize=4.8, markeredgewidth=0.0,
            label=model, zorder=3,
        )
        ax.errorbar(
            xs, means, yerr=sems, fmt="none", ecolor="#333333",
            elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=2,
        )

    ax.set_xlim(-0.28, len(FEWSHOT_BUDGETS) - 0.72)
    y_min = 0.6
    if all_means:
        lowest = min(mean - sem for mean, sem in zip(all_means, all_sems))
        if lowest < 0.6:
            y_min = max(0.0, math.floor(lowest * 10.0) / 10.0)
    ax.set_ylim(y_min, 1.0)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"{value}%" for value in FEWSHOT_BUDGETS], fontsize=10)
    y_ticks = [
        round(y_min + 0.1 * index, 1)
        for index in range(int(round((1.0 - y_min) / 0.1)) + 1)
    ]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{value:.1f}" for value in y_ticks], fontsize=10)
    show_axes(ax, 10)
    side_label(ax, r"Accuracy- $x$% data", 0.070)
    handles = [
        Patch(facecolor=FEWSHOT_COLORS[model], edgecolor="none")
        for model in FEWSHOT_LEGEND_ORDER
    ]
    ax.legend(
        handles=handles, labels=list(FEWSHOT_LEGEND_ORDER),
        loc="lower left", bbox_to_anchor=(-0.01, 1.01),
        ncol=3, frameon=False, fontsize=9.3,
        handlelength=0.8, handleheight=0.8,
        handletextpad=0.3, columnspacing=1.0, borderaxespad=0.0,
    )
    ax.text(
        0.055, 0.955, "Dots: mean value\nError bars: ± s.e.m.",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.8,
    )
    n_seeds = max(
        (len(group["seeds"]) for group in groups.values()), default=0
    )
    ax.text(
        0.98, 0.04, f"(n = {n_seeds} seeds)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
    )


def collect_missing(groups):
    missing = []
    for model in MODELS:
        if (model, 100) not in groups:
            missing.append((model, 100))
    for model in FEWSHOT_MODELS:
        for budget in FEWSHOT_BUDGETS:
            if (model, budget) not in groups:
                missing.append((model, budget))
    return missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path("results/task5_hcpya"),
        help="Directory with <Model>_<budget>/metrics.json from task5_hcpya.py",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Figure destination (default: <input-dir>/figures)",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (args.output_dir or input_dir / "figures").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    global FONT_FAMILY
    FONT_FAMILY = resolve_font_family()
    groups = load_groups(input_dir)
    missing = collect_missing(groups)
    if missing:
        print(
            "WARNING: missing groups: "
            + ", ".join(f"{model} {budget}%" for model, budget in missing),
            file=sys.stderr,
        )
    state_values = load_state_values(input_dir)
    bar_data = build_bar_data(groups, state_values)

    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })
    fig = plt.figure(figsize=(14.6, 6.9), facecolor="white")
    ax_bars = fig.add_axes([0.072, 0.512, 0.883, 0.351])
    ax_few = fig.add_axes([0.072, 0.0947, 0.261, 0.300])

    draw_bar_panel(fig, ax_bars, bar_data)
    draw_fewshot_panel(fig, ax_few, groups)

    fig.text(0.023, 0.956, "a", fontsize=21, fontweight="bold",
             ha="left", va="top")
    fig.text(0.047, 0.956, "tfMRI state classification",
             fontsize=15, ha="left", va="top")
    n_seeds = max(
        (len(group["seeds"]) for group in groups.values()), default=0
    )
    fig.text(
        0.957, 0.916,
        "Bar height: mean value   Error bars: ± s.e.m.   "
        "* P < 0.05  ** P < 0.01  *** P < 0.001 (two-sided paired t-test)   n = "
        f"{n_seeds} seeds",
        ha="right", va="top", fontsize=8.6,
    )

    for extension in ("png", "pdf", "svg"):
        target = output_dir / f"Fig6a.{extension}"
        kwargs = {"facecolor": "white", "bbox_inches": None}
        if extension == "png":
            kwargs["dpi"] = args.dpi
        fig.savefig(target, **kwargs)
    plt.close(fig)

    table = {"overall": {}, "per_state": {}, "few_shot": {}}
    for model in MODELS:
        group = groups.get((model, 100))
        if group is not None:
            table["overall"][model] = {
                "mean": round(group["mean"], 4),
                "sem": round(group["sem"], 4),
                "seeds": group["seeds"],
            }
        states = {}
        for class_index, label in enumerate(STATE_LABELS):
            seed_acc = state_values.get(model, {}).get(class_index, {})
            if seed_acc:
                values = [seed_acc[seed] for seed in sorted(seed_acc)]
                mean, sem = sample_stats(values)
                states[label] = {"mean": round(mean, 4),
                                 "sem": round(sem, 4)}
        if states:
            table["per_state"][model] = states
    for model in FEWSHOT_MODELS:
        table["few_shot"][model] = {}
        for budget in FEWSHOT_BUDGETS:
            group = groups.get((model, budget))
            if group is not None:
                table["few_shot"][model][f"{budget}%"] = {
                    "mean": round(group["mean"], 4),
                    "sem": round(group["sem"], 4),
                    "seeds": group["seeds"],
                }
    (output_dir / "Fig6a_values.json").write_text(
        json.dumps(table, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output_dir / 'Fig6a.png'}")
    for model in MODELS:
        for budget in sorted(b for (m, b) in groups if m == model):
            group = groups[(model, budget)]
            print(
                f"{model:11s} {budget:>3d}%: "
                f"{group['mean']:.2f} +/- {group['sem']:.2f} s.e.m. "
                f"({len(group['seeds'])} seeds)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
