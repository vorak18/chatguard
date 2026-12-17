"""`python -m benchmarks.plots.readme_tables`: writes the results block of README.md from the reports.

`--check` rewrites nothing: it fails when the block differs from the reports or when the prose
outside the block and outside code fences carries a number the reports do not back.
"""

import argparse
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.plots.__main__ import newest_report
from benchmarks.plots.render import ALL, MODEL_NAMES
from benchmarks.report import RESULTS, ROOT

START = "<!-- results:start -->"
END = "<!-- results:end -->"
LABELS = ("obscenity", "insult", "threat")
FPR_KEY = "0.01"
P99_RATE = 100
EMPTY = "-"
DOC_NUMBERS = {"1%", "2%", "5%", "95%", "4.0", "2.0", "3.12"}
NUMBER = re.compile(r"\d+(?:\.\d+)?\s?%|\d+\.\d+")
FENCE = re.compile(r"```.*?```", re.DOTALL)
INLINE = re.compile(r"`[^`\n]*`")

log = logging.getLogger("benchmarks.plots.readme_tables")


@dataclass(frozen=True)
class Sources:
    """Paths shown under the tables, relative to the repository root."""

    report: str
    intervals: str
    baseline: str
    rubert: str


Report = Mapping[str, Any]


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _with_ci(value: float, ci: Sequence[float]) -> str:
    return f"{_fmt(value)} ({_fmt(ci[0])}-{_fmt(ci[1])})"


def _pct(value: float, digits: int) -> str:
    return f"{100 * value:.{digits}f} %"


def _ms(value: float) -> str:
    return f"{value:.1f}"


def _count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    align = [":--", *["--:"] * (len(header) - 1)]
    lines = [header, align, *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _short(commit: str) -> str:
    return commit[:7]


def _models_by_family(report: Report) -> dict[str, Mapping[str, Any]]:
    return {model["family"]: model for model in report["models"]}


def _quality_index(report: Report) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    return {(r["model_id"], r["condition"], r["family"]): r["metrics"] for r in report["quality"]}


def _interval_index(intervals: Report) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    return {(r["model_id"], r["condition"], r["family"]): r["ci95"] for r in intervals["quality"]}


def _model_tables(report: Report, baseline: Report, rubert: Report, sources: Sources) -> str:
    named = (("tfidf_linear", baseline), ("rubert_tiny2", rubert))
    by_family = _models_by_family(report)
    n_test = rubert["metrics"]["pr_auc"]["macro"]["n"]
    quality = []
    recall = []
    cost = []
    p99 = {
        stage["model_id"]: stage["latency_ms"]["p99"]
        for stage in report["load"]
        if stage["scenario"] == "ml_grpc_direct"
        and stage["mean_batch_size"] == 1
        and stage["target_rps"] == P99_RATE
    }
    for family, model in named:
        name = MODEL_NAMES[family]
        pr_auc = model["metrics"]["pr_auc"]
        macro_f1 = model["metrics"]["macro_f1"]
        quality.append(
            [
                name,
                *(_with_ci(pr_auc[label]["value"], pr_auc[label]["ci95"]) for label in LABELS),
                _with_ci(pr_auc["macro"]["value"], pr_auc["macro"]["ci95"]),
                _with_ci(macro_f1["value"], macro_f1["ci95"]),
            ]
        )
        at_fpr = model["metrics"]["recall_at_fpr"][FPR_KEY]
        recall.append([name, *(_with_ci(at_fpr[label]["recall"], at_fpr[label]["ci95"]) for label in LABELS)])
        cpu = model["inference_cpu_batch32"]
        served = p99.get(by_family[family]["model_id"])
        cost.append(
            [
                name,
                _count(by_family[family]["params"]),
                _ms(cpu["median_ms"]),
                _ms(cpu["p95_ms"]),
                EMPTY if served is None else _ms(served),
            ]
        )
    labels = [label.upper() for label in LABELS]
    return "\n\n".join(
        [
            f"Test-сплит OK.ru, сообщений: {_count(n_test)}. Пороги для macro-F1 выбраны на val. "
            "В скобках 95% бутстрап-интервал (1000 ресемплов, seed 1337).",
            _table(
                ["Модель", *(f"PR-AUC {label}" for label in labels), "PR-AUC macro", "macro-F1"],
                quality,
            ),
            f"Recall при FPR = 1% относительно NORMAL, {_count(at_fpr[LABELS[0]]['n_neg'])} отрицательных:",
            _table(["Модель", *labels], recall),
            "Размер и скорость. CPU: ONNX Runtime или scikit-learn, батч из 32 текстов val. "
            "gRPC p99: модель за ml.server, батч 1, 100 запросов/с, генератор на той же машине; "
            "для baseline замер не снимался.",
            _table(
                [
                    "Модель",
                    "Параметры",
                    "CPU, батч 32, медиана, мс",
                    "CPU, батч 32, p95, мс",
                    "gRPC p99, мс",
                ],
                cost,
            ),
            f"Файлы: `{sources.baseline}` (коммит `{_short(baseline['git_commit'])}`), "
            f"`{sources.rubert}` (коммит `{_short(rubert['git_commit'])}`), "
            f"`{sources.report}` (коммит `{_short(report['git_commit'])}`).",
        ]
    )


def _adversarial_tables(report: Report, intervals: Report, sources: Sources) -> str:
    by_family = _models_by_family(report)
    metrics = _quality_index(report)
    cis = _interval_index(intervals)
    bert = by_family["rubert_tiny2"]["model_id"]
    restoration = {**report["deobfuscator"]["by_family"], ALL: report["deobfuscator"]["restoration_rate"]}
    families = [*report["deobfuscator"]["by_family"], ALL]

    def cell(model: str, condition: str, family: str) -> tuple[str, str]:
        key = (model, condition, family)
        recall = _with_ci(metrics[key]["recall_at_policy"], cis[key]["recall_at_policy"])
        return recall, _pct(metrics[key]["fpr_at_policy"], 2)

    clean_recall, clean_fpr = cell(bert, "clean", ALL)
    rows = [["без искажений", clean_recall, EMPTY, clean_fpr, EMPTY, EMPTY]]
    for family in families:
        raw_recall, raw_fpr = cell(bert, "obfuscated_raw", family)
        deobf_recall, deobf_fpr = cell(bert, "obfuscated_deobf", family)
        label = "все семейства" if family == ALL else family
        rows.append([label, raw_recall, deobf_recall, raw_fpr, deobf_fpr, _fmt(restoration[family])])
    recall_table = _table(
        [
            "Семейство",
            "Recall без де-обфускатора",
            "Recall с де-обфускатором",
            "FPR без",
            "FPR с",
            "Восстановлено до оригинала",
        ],
        rows,
    )

    ordered = (by_family["tfidf_linear"]["model_id"], bert)
    compare_rows = []
    for model in ordered:
        name = MODEL_NAMES[next(f for f, m in by_family.items() if m["model_id"] == model)]
        compare_rows.append(
            [
                name,
                *(
                    _with_ci(
                        metrics[(model, condition, ALL)]["pr_auc_macro"],
                        cis[(model, condition, ALL)]["pr_auc_macro"],
                    )
                    for condition in ("clean", "obfuscated_raw", "obfuscated_deobf")
                ),
            ]
        )
    compare_table = _table(
        [
            "Модель",
            "PR-AUC macro, без искажений",
            "искажённые, без де-обфускатора",
            "искажённые, с де-обфускатором",
        ],
        compare_rows,
    )

    dictionary = report["profanity"]
    dictionary_rows = [
        [
            "все семейства" if family == ALL else family,
            _fmt(
                dictionary["detected_obfuscated_raw"]
                if family == ALL
                else dictionary["by_family"][family]["raw"]
            ),
            _fmt(
                dictionary["detected_obfuscated_deobf"]
                if family == ALL
                else dictionary["by_family"][family]["deobf"]
            ),
        ]
        for family in [*dictionary["by_family"], ALL]
    ]
    dictionary_table = _table(
        ["Семейство", "Мат найден без де-обфускатора", "Мат найден с де-обфускатором"], dictionary_rows
    )
    false_positives = round(dictionary["false_positive_rate_clean"] * dictionary["n_clean_corpus"])

    sizes = {
        (r["family"], r["condition"]): (r["n_toxic"], r["n_normal"])
        for r in report["quality"]
        if r["model_id"] == bert
    }
    per_family = sizes[(families[0], "obfuscated_raw")]
    pooled = sizes[(ALL, "obfuscated_raw")]
    return "\n\n".join(
        [
            "Adversarial-набор строится из test-сплита, seed 1337. Профиль политики `ooc`, пороги из "
            f"`configs/policy.yaml`. В строке семейства {_count(per_family[0])} токсичных и "
            f"{_count(per_family[1])} NORMAL-сообщений, в строке «все семейства» "
            f"{_count(pooled[0])} и {_count(pooled[1])}. "
            "Recall считается по токсичным, FPR по искажённым NORMAL. В скобках 95% интервал.",
            "rubert-tiny2, решение политики `ooc`:",
            recall_table,
            "Сравнение моделей по PR-AUC macro на тех же сообщениях:",
            compare_table,
            "Словарь мата: доля искажённых сообщений, где мат найден. Опорой служат test-сообщения, "
            f"в которых словарь находит мат в чистом виде ({_count(dictionary['n_reference'])} сообщений). "
            "Это устойчивость к обходам, а не полнота словаря.",
            dictionary_table,
            f"Ложные срабатывания словаря на чистом golden-корпусе: {false_positives} из "
            f"{_count(dictionary['n_clean_corpus'])}.",
            f"Файлы: `{sources.report}`, `{sources.intervals}` (коммит `{_short(report['git_commit'])}`).",
        ]
    )


def _load_table(stages: Sequence[Report]) -> str:
    rows = [
        [
            f"{stage['target_rps']}",
            _ms(stage["achieved_rps"]),
            _ms(stage["mean_batch_size"]),
            _ms(stage["latency_ms"]["p50"]),
            _ms(stage["latency_ms"]["p99"]),
            _ms(stage["latency_ms"]["p999"]),
            f"{stage['errors']}",
            _pct(stage["shed"] / stage["requests"], 1),
        ]
        for stage in sorted(stages, key=lambda s: s["target_rps"])
    ]
    return _table(
        [
            "Цель, запросов/с",
            "Достигнуто, запросов/с",
            "Средний батч",
            "p50, мс",
            "p99, мс",
            "p99.9, мс",
            "Ошибки",
            "Деградированные ответы (shed)",
        ],
        rows,
    )


def _load_tables(report: Report, sources: Sources) -> str:
    env = report["environment"]
    docker = "в Docker" if env["in_docker"] else "без Docker"
    http = [s for s in report["load"] if s["scenario"] == "service_http"]
    grpc = [s for s in report["load"] if s["scenario"] == "ml_grpc_direct" and s["mean_batch_size"] == 1]
    return "\n\n".join(
        [
            f"Железо: {env['cpu']}, {env['cpu_cores']} логических ядер, {env['ram_gb']} ГБ RAM, {env['os']}, "
            f"бэкенд модели `{env['inference_backend']}`, {docker}. Генератор нагрузки, сервис и ml.server "
            "работают на одной машине. Нагрузка открытым циклом, 60 с на ступень после 10 с прогрева. "
            "Задержки (p50, p99, p99.9) считаются по всем ответам, включая быстрые деградированные: "
            "shed — запросы, на которые сервис ответил запасным решением, потому что очередь к модели "
            "была полна или breaker был открыт.",
            "Сервис целиком, HTTP `POST /v1/moderate`:",
            _load_table(http),
            "Модель напрямую, gRPC, одно сообщение на запрос:",
            _load_table(grpc),
            f"Файл: `{sources.report}` (коммит `{_short(report['git_commit'])}`). "
            "Ступени с батчем 8 и 32 — в том же файле и на графике.",
        ]
    )


def render_block(
    report: Report, intervals: Report, baseline: Report, rubert: Report, *, sources: Sources
) -> str:
    """The whole block including both markers."""
    parts = [
        START,
        "### Модели на test",
        _model_tables(report, baseline, rubert, sources),
        "### Устойчивость к искажениям",
        _adversarial_tables(report, intervals, sources),
        "### Нагрузка",
        _load_tables(report, sources),
        END,
    ]
    return "\n\n".join(parts)


def replace_block(text: str, block: str) -> str:
    """Raises ValueError unless the text holds one start marker followed by one end marker."""
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"README must hold exactly one {START} and one {END}")
    head, rest = text.split(START)
    _, tail = rest.split(END)
    return head + block + tail


def claims(report: Report, intervals: Report, baseline: Report, rubert: Report) -> dict[str, str]:
    """Numbers the prose around the block may quote, formatted the way the prose writes them."""
    by_family = _models_by_family(report)
    metrics = _quality_index(report)
    bert, tfidf = by_family["rubert_tiny2"]["model_id"], by_family["tfidf_linear"]["model_id"]
    out = {
        "clean_change_rate": _pct(report["deobfuscator"]["clean_change_rate"], 1),
        "fpr_clean_ooc": _pct(metrics[(bert, "clean", ALL)]["fpr_at_policy"], 2),
        "fpr_masks_ooc_deobf": _pct(metrics[(bert, "obfuscated_deobf", "masks")]["fpr_at_policy"], 2),
        "dictionary_holdout": _pct(report["profanity"]["by_family"]["holdout"]["deobf"], 1),
        "recall_ooc_clean": _fmt(metrics[(bert, "clean", ALL)]["recall_at_policy"]),
        "recall_ooc_raw": _fmt(metrics[(bert, "obfuscated_raw", ALL)]["recall_at_policy"]),
        "recall_ooc_deobf": _fmt(metrics[(bert, "obfuscated_deobf", ALL)]["recall_at_policy"]),
        "fpr_ooc_raw": _pct(metrics[(bert, "obfuscated_raw", ALL)]["fpr_at_policy"], 2),
        "fpr_ooc_deobf": _pct(metrics[(bert, "obfuscated_deobf", ALL)]["fpr_at_policy"], 2),
    }
    http = {s["target_rps"]: s for s in report["load"] if s["scenario"] == "service_http"}
    out["http_p99_at_250"] = _ms(http[250]["latency_ms"]["p99"])
    out["http_shed_at_500"] = _pct(http[500]["shed"] / http[500]["requests"], 1)
    for name, model in (("rubert", bert), ("tfidf", tfidf)):
        for condition in ("obfuscated_raw", "obfuscated_deobf"):
            out[f"pr_auc_macro_{name}_{condition}"] = _fmt(metrics[(model, condition, ALL)]["pr_auc_macro"])
    return out


def _prose(text: str) -> str:
    without_block = re.sub(re.escape(START) + r".*?" + re.escape(END), "", text, flags=re.DOTALL)
    return INLINE.sub("", FENCE.sub("", without_block))


def check(
    readme: str, report: Report, intervals: Report, baseline: Report, rubert: Report, *, sources: Sources
) -> list[str]:
    """Problems found in the README; empty when every number is backed by the reports."""
    problems = []
    expected = render_block(report, intervals, baseline, rubert, sources=sources)
    try:
        if replace_block(readme, expected) != readme:
            problems.append(
                "results block differs from the reports: run python -m benchmarks.plots.readme_tables"
            )
    except ValueError as err:
        problems.append(str(err))
    allowed = {
        re.sub(r"\s", "", t)
        for value in claims(report, intervals, baseline, rubert).values()
        for t in NUMBER.findall(value)
    }
    allowed |= DOC_NUMBERS
    for token in NUMBER.findall(_prose(readme)):
        if re.sub(r"\s", "", token) not in allowed:
            problems.append(f"number in prose without a source in the reports: {token}")
    return problems


def _load(path: Path) -> Report:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.plots.readme_tables", description=__doc__)
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--report", type=Path, help="default: the newest one in benchmarks/results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report_path = args.report or newest_report(RESULTS)
    intervals_path = report_path.with_name(report_path.name.replace("report-", "intervals-"))
    reports = ROOT / "ml" / "reports"
    sources = Sources(
        report=f"benchmarks/results/{report_path.name}",
        intervals=f"benchmarks/results/{intervals_path.name}",
        baseline="ml/reports/baseline.json",
        rubert="ml/reports/rubert_tiny2.json",
    )
    inputs = (
        _load(report_path),
        _load(intervals_path),
        _load(reports / "baseline.json"),
        _load(reports / "rubert_tiny2.json"),
    )
    text = args.readme.read_text(encoding="utf-8")
    if args.check:
        problems = check(text, *inputs, sources=sources)
        for problem in problems:
            log.error("%s", problem)
        sys.exit(1 if problems else 0)
    args.readme.write_text(replace_block(text, render_block(*inputs, sources=sources)), encoding="utf-8")
    log.info("wrote the results block of %s from %s", args.readme, report_path.name)


if __name__ == "__main__":
    main()
