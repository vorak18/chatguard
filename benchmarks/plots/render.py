"""The four charts. Positions carry the values; no number is printed rounded next to a mark."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

# Okabe-Ito-like pair validated for colour-vision deficiency; the marker shape differs too.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ALL = "all"
CONDITIONS = (
    ("obfuscated_raw", "без де-обфускатора", ORANGE, "o"),
    ("obfuscated_deobf", "с де-обфускатором", BLUE, "s"),
)
MODEL_NAMES = {"rubert_tiny2": "rubert-tiny2", "tfidf_linear": "baseline TF-IDF + LR"}
SLO_FAILED = 0.001
SLO_P99_MS = 50.0
MACRO = "recall_at_fpr_1pct_macro"

STYLE: Any = {
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 160,
}


def _rows(names: Sequence[str]) -> list[str]:
    """Families in report order with the pooled row last."""
    return [*(name for name in names if name != ALL), ALL]


def _family_axis(axes: Axes, families: Sequence[str]) -> None:
    axes.set_yticks(range(len(families)), ["все семейства" if f == ALL else f for f in families])
    axes.set_ylim(len(families) - 0.5, -0.5)
    axes.tick_params(axis="y", length=0, labelcolor=INK)
    axes.grid(axis="x")
    axes.set_axisbelow(True)


def _finish(figure: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, bbox_inches="tight")
    plt.close(figure)
    return out


def _paired_bars(axes: Axes, families: Sequence[str], values: Sequence[Sequence[float]]) -> None:
    for offset, series, (_, label, color, _) in zip((-0.2, 0.2), values, CONDITIONS, strict=True):
        axes.barh([i + offset for i in range(len(families))], series, height=0.36, color=color, label=label)
    _family_axis(axes, families)
    axes.set_xlim(0, 1)


def plot_profanity(report: Mapping[str, Any], out: Path) -> Path:
    section = report["profanity"]
    families = _rows(list(section["by_family"]))
    pooled = {"raw": section["detected_obfuscated_raw"], "deobf": section["detected_obfuscated_deobf"]}
    rates = {**section["by_family"], ALL: pooled}
    figure, axes = plt.subplots(figsize=(7.5, 5.0))
    _paired_bars(axes, families, [[rates[f][key] for f in families] for key in ("raw", "deobf")])
    axes.set_xlabel("доля искажённых сообщений, где словарь нашёл мат (0–1)")
    axes.set_title("Словарь мата: устойчивость к обходам (не полнота словаря)", loc="left")
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncols=2)
    return _finish(figure, out)


def plot_restoration(report: Mapping[str, Any], out: Path) -> Path:
    section = report["deobfuscator"]
    families = _rows(list(section["by_family"]))
    rates = {**section["by_family"], ALL: section["restoration_rate"]}
    figure, axes = plt.subplots(figsize=(7.5, 4.2))
    axes.barh(range(len(families)), [rates[f] for f in families], height=0.6, color=BLUE)
    # A bar of zero length is invisible and reads as missing data.
    for row, family in enumerate(families):
        if rates[family] == 0:
            axes.text(0.008, row, "0", va="center", color=MUTED)
    _family_axis(axes, families)
    axes.set_xlim(0, 1)
    axes.set_xlabel("доля токсичных сообщений, восстановленных до нормализованного оригинала (0–1)")
    axes.set_title("Де-обфускатор: восстановление по семействам искажений", loc="left")
    return _finish(figure, out)


def plot_quality(report: Mapping[str, Any], intervals: Mapping[str, Any], out: Path) -> Path:
    family_of = {model["model_id"]: model["family"] for model in report["models"]}
    metrics = {(r["model_id"], r["condition"], r["family"]): r["metrics"] for r in report["quality"]}
    ci = {(r["model_id"], r["condition"], r["family"]): r for r in intervals["quality"]}
    ids = sorted({r["model_id"] for r in report["quality"]}, key=lambda m: family_of[m] != "rubert_tiny2")
    families = _rows(list(dict.fromkeys(r["family"] for r in report["quality"] if r["condition"] != "clean")))

    def at_policy(key: tuple[str, str, str]) -> tuple[float, list[float]]:
        return metrics[key]["recall_at_policy"], ci[key]["ci95"]["recall_at_policy"]

    def at_fpr(key: tuple[str, str, str]) -> tuple[float, list[float]]:
        return ci[key][MACRO]["value"], ci[key][MACRO]["ci95"]

    panels = []
    for model_id in ids:
        name = MODEL_NAMES[family_of[model_id]]
        if metrics[model_id, "clean", ALL]["recall_at_policy"] is not None:
            panels.append((model_id, f"{name}: recall на порогах ooc", at_policy))
        panels.append((model_id, f"{name}: Recall@FPR 1% (среднее по меткам)", at_fpr))

    figure, grid = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 5.2), sharey=True, squeeze=False)
    for axes, (model_id, title, value) in zip(grid[0], panels, strict=True):
        for offset, (condition, label, color, marker) in zip((-0.17, 0.17), CONDITIONS, strict=True):
            points = [value((model_id, condition, family)) for family in families]
            y = [i + offset for i in range(len(families))]
            axes.hlines(y, [p[1][0] for p in points], [p[1][1] for p in points], color=color, linewidth=2)
            axes.plot(
                [p[0] for p in points],
                y,
                marker,
                color=color,
                markersize=6,
                markeredgecolor="white",
                label=label,
            )
        clean = value((model_id, "clean", ALL))[0]
        axes.axvline(clean, color=MUTED, linewidth=1, linestyle="--", label="чистый текст")
        _family_axis(axes, families)
        axes.set_title(title, loc="left")
        axes.set_xlabel("recall (0–1), 95% бутстрап-интервал")
    # Shared limits from the data: recall near 1 would otherwise flatten into the right edge.
    low = min(axes.get_xlim()[0] for axes in grid[0])
    for axes in grid[0]:
        axes.set_xlim(max(0.0, low), 1.01)
    handles, labels = grid[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncols=3)
    figure.tight_layout()
    return _finish(figure, out)


def _scenarios(stages: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = {}
    for stage in stages:
        if stage["scenario"] == "ml_grpc_direct":
            name = f"модель по gRPC, батч {stage['mean_batch_size']:g}"
        else:
            name = "сервис по HTTP"
        out.setdefault(name, []).append(stage)
    return {name: sorted(rows, key=lambda s: s["target_rps"]) for name, rows in out.items()}


def plot_latency(report: Mapping[str, Any], out: Path) -> Path:
    scenarios = _scenarios(report["load"])
    figure, grid = plt.subplots(
        2,
        len(scenarios),
        figsize=(3.6 * len(scenarios), 5.6),
        sharey="row",
        squeeze=False,
        height_ratios=(3, 1.3),
    )
    plain = FuncFormatter(lambda value, _: f"{value:g}")
    for column, (name, stages) in enumerate(scenarios.items()):
        rates = [s["target_rps"] for s in stages]
        failed = [(s["errors"] + s["shed"]) / s["requests"] for s in stages]
        top, bottom = grid[0][column], grid[1][column]
        for key, color, marker in (("p50", BLUE, "o"), ("p99", ORANGE, "s")):
            top.plot(
                rates,
                [s["latency_ms"][key] for s in stages],
                color=color,
                marker=marker,
                linewidth=2,
                markersize=6,
                label=key,
            )
        marked = [
            (s["target_rps"], s["latency_ms"]["p99"])
            for s, f in zip(stages, failed, strict=True)
            if f > SLO_FAILED
        ]
        if marked:
            top.plot(
                *zip(*marked, strict=True),
                "x",
                color=INK,
                markersize=10,
                markeredgewidth=2,
                linestyle="none",
                label="отказы + shed > 0.1%",
            )
        top.axhline(SLO_P99_MS, color=MUTED, linewidth=1, linestyle="--", label="p99 = 50 мс")
        top.set_yscale("log")
        top.yaxis.set_major_formatter(plain)
        top.set_title(name, loc="left")
        bottom.bar(range(len(rates)), [100 * f for f in failed], color=INK, width=0.6)
        bottom.set_xticks(range(len(rates)), [f"{r:g}" for r in rates], rotation=45)
        bottom.set_ylim(0, 100)
        bottom.set_xlabel("целевая интенсивность, запросов/с")
        top.set_xscale("log")
        top.set_xticks(rates, [f"{r:g}" for r in rates], rotation=45)
        top.xaxis.set_minor_locator(NullLocator())
        top.xaxis.set_minor_formatter(NullFormatter())
        for axes in (top, bottom):
            axes.grid(axis="y")
            axes.set_axisbelow(True)
    grid[0][0].set_ylabel("задержка, мс (лог. шкала)")
    grid[1][0].set_ylabel("отказы + shed, %")
    legend: dict[str, Any] = {}
    for axes in grid[0]:
        handles, labels = axes.get_legend_handles_labels()
        legend |= dict(zip(labels, handles, strict=True))
    figure.legend(
        legend.values(), legend.keys(), loc="lower center", bbox_to_anchor=(0.5, -0.05), ncols=len(legend)
    )
    figure.text(
        0.5,
        -0.08,
        "p50 и p99 считаются по всем ответам, включая быстрые отказы. "
        "При батче N один запрос gRPC несёт N сообщений.",
        ha="center",
        color=MUTED,
    )
    figure.tight_layout()
    return _finish(figure, out)


def render(report_path: Path, intervals_path: Path, out_dir: Path) -> list[Path]:
    """Raises KeyError when the report lacks a section a chart needs."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    intervals = json.loads(intervals_path.read_text(encoding="utf-8"))
    with plt.rc_context():
        plt.rcParams.update(STYLE)
        return [
            plot_profanity(report, out_dir / "profanity_raw_vs_deobf.png"),
            plot_quality(report, intervals, out_dir / "quality_raw_vs_deobf.png"),
            plot_latency(report, out_dir / "latency_vs_rps.png"),
            plot_restoration(report, out_dir / "deobf_restoration.png"),
        ]
