"""官方公开数据接入与回放验证（published）。

数据由项目组从公开来源检索、整理并导出为 CSV，来源、口径与限制见
`data/official/manifest.json` 与 `docs/DATA_TRUST.md`。

边界（必须随结果一起说明）：
- GB 碳时序：英国电网 2023-01-01 的 48 小时数据，不是青海电网，也不是本机房实测；
  actual 是事后估计值，forecast 才是决策时点可用的值。
- Eagle 作业：NREL HPC 作业，不是 LLM 推理；GPU/节点为申请数，模型与工作量未公开。
- SPEC 功率：北京单节点 CPU 服务器测试，不是昇腾 910B。
- 青海因子：年度平均值，只能用于年度碳核算校准，不能识别日内低碳窗口。

这些数据用于“方法可验证”，不能宣称“同一昇腾机房的生产闭环”。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from providers.base import Segment, coverage_issues

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "official"

GB_FILE = "gb_carbon_2023-01-01_48h.csv"
EAGLE_FILE = "eagle_jobs_2023-01-01.csv"
SPEC_FILE = "spec_power_2023-02-28.csv"
QINGHAI_FILE = "qinghai_official_2021_2023.csv"
MANIFEST_FILE = "manifest.json"

MIN_FEEDBACK_SAMPLES = 5
MAX_CALIBRATION_FACTOR = 1.35


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(name: str) -> List[Dict[str, str]]:
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"缺少公开数据文件: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value in (None, ""):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


@lru_cache(maxsize=1)
def load_manifest() -> Dict[str, Any]:
    path = DATA_DIR / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"缺少数据清单: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest() -> Dict[str, bool]:
    """逐文件核对 SHA-256，确认导出的 CSV 未被改动。"""
    manifest = load_manifest()
    result = {}
    for key, meta in manifest.get("datasets", {}).items():
        path = DATA_DIR / meta["file"]
        result[key] = path.is_file() and _sha256(path) == meta.get("sha256")
    return result


def dataset_catalog() -> List[Dict[str, Any]]:
    """给界面用的数据目录：来源、期间、条数、可信度、链接。"""
    catalog = []
    for key, meta in load_manifest().get("datasets", {}).items():
        catalog.append({
            "dataset": key,
            "title": meta.get("title", key),
            "publisher": meta.get("publisher", ""),
            "url": meta.get("url", ""),
            "trust": meta.get("trust", ""),
            "rows": meta.get("rows", 0),
            "timezone": meta.get("timezone", ""),
            "limitations": meta.get("limitations", ""),
        })
    return catalog


# ============================================================
# GB 碳强度时序：覆盖检查 + 预测/实际回放
# ============================================================

@lru_cache(maxsize=1)
def gb_carbon_segments() -> Tuple[Dict[str, Any], ...]:
    segments = []
    for row in _read_csv(GB_FILE):
        start = datetime.fromisoformat(row["start_utc"])
        end = datetime.fromisoformat(row["end_utc"])
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        actual = _float(row["actual_kg_per_kwh"])
        forecast = _float(row["forecast_kg_per_kwh"])
        if actual is None or forecast is None:
            continue
        segments.append({
            "start": start,
            "end": end,
            "actual_kg": actual,
            "forecast_kg": forecast,
            "actual_g": actual * 1000.0,
            "forecast_g": forecast * 1000.0,
            "minutes": (end - start).total_seconds() / 60.0,
        })
    segments.sort(key=lambda item: item["start"])
    return tuple(segments)


def gb_coverage_issues() -> List[str]:
    segments = gb_carbon_segments()
    if not segments:
        return ["GB 碳数据为空"]
    issues = coverage_issues(
        [Segment(s["start"], s["end"], s["actual_kg"]) for s in segments],
        segments[0]["start"],
        segments[-1]["end"],
        tolerance=timedelta(seconds=0),
    )
    return [issue.message for issue in issues]


def _p80(values: Iterable[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("不能对空样本计算 P80")
    return ordered[math.ceil(len(ordered) * 0.8) - 1]


def gb_replay(window_slots: int = 4, max_wait_slots: int = 12) -> Dict[str, Any]:
    """用 forecast 选窗口、用 actual 结算，量化“预测误差吃掉多少移峰收益”。

    window_slots=4 → 2 小时；max_wait_slots=12 → 最多等 6 小时。
    只统计“事后确实存在移峰空间”的决策点（immediate 比 hindsight 差）。
    """
    segments = gb_carbon_segments()
    actual = [s["actual_kg"] for s in segments]
    forecast = [s["forecast_kg"] for s in segments]
    n = len(actual)
    if n < window_slots + 2:
        raise ValueError("GB 数据不足以做回放")

    captures: List[float] = []
    planned_savings: List[float] = []
    hindsight_savings: List[float] = []
    examples: List[Dict[str, Any]] = []

    last_start = n - window_slots - max_wait_slots
    for index in range(0, max(0, last_start) + 1):
        candidates = range(index, min(index + max_wait_slots, n - window_slots) + 1)
        actual_cost = {j: sum(actual[j:j + window_slots]) for j in candidates}
        forecast_cost = {j: sum(forecast[j:j + window_slots]) for j in candidates}
        baseline = actual_cost[index]
        best = min(actual_cost.values())
        planned_start = min(forecast_cost, key=forecast_cost.get)
        planned = actual_cost[planned_start]
        if baseline - best <= 1e-12:
            continue
        capture = (baseline - planned) / (baseline - best)
        captures.append(capture)
        planned_savings.append((baseline - planned) / baseline)
        hindsight_savings.append((baseline - best) / baseline)
        examples.append({
            "decision_index": index,
            "decision_time": segments[index]["start"].isoformat(),
            "planned_start": segments[planned_start]["start"].isoformat(),
            "immediate_kg_per_kwh": round(baseline / window_slots, 6),
            "planned_kg_per_kwh": round(planned / window_slots, 6),
            "hindsight_kg_per_kwh": round(best / window_slots, 6),
            "capture": round(capture, 6),
        })

    if not captures:
        raise ValueError("GB 数据中没有可移峰的决策点")

    examples.sort(key=lambda item: item["capture"])
    median_index = len(examples) // 2

    return {
        "segments": n,
        "hours": n * 0.5,
        "window_hours": window_slots * 0.5,
        "max_wait_hours": max_wait_slots * 0.5,
        "coverage_ok": not gb_coverage_issues(),
        "coverage_issues": gb_coverage_issues(),
        "mae_g": round(
            sum(abs(s["actual_g"] - s["forecast_g"]) for s in segments) / n, 2
        ),
        "bias_g": round(
            sum(s["forecast_g"] - s["actual_g"] for s in segments) / n, 2
        ),
        "n_points": len(captures),
        "mean_capture": round(sum(captures) / len(captures), 6),
        "median_capture": round(sorted(captures)[median_index], 6),
        "mean_planned_saving_pct": round(
            sum(planned_savings) / len(planned_savings) * 100, 4
        ),
        "mean_hindsight_saving_pct": round(
            sum(hindsight_savings) / len(hindsight_savings) * 100, 4
        ),
        "share_capture_gt50": round(
            sum(1 for c in captures if c > 0.5) / len(captures), 4
        ),
        "share_non_positive": round(
            sum(1 for c in captures if c <= 0) / len(captures), 4
        ),
        "example": examples[median_index],
    }


# ============================================================
# Eagle 作业：耗时/等待分布 + 校准与安全裕量回测
# ============================================================

@lru_cache(maxsize=1)
def eagle_jobs() -> Tuple[Dict[str, Any], ...]:
    jobs = []
    for row in _read_csv(EAGLE_FILE):
        submit = datetime.fromisoformat(row["submit_raw"])
        start = datetime.fromisoformat(row["start_raw"])
        end = datetime.fromisoformat(row["end_raw"])
        run_sec = _float(row["run_sec"], 0.0) or 0.0
        wait_min = (start - submit).total_seconds() / 60.0
        jobs.append({
            "job_id": row["job_id"],
            "submit": submit,
            "start": start,
            "end": end,
            "status": row["status"],
            "partition": row["partition"],
            "gpus_req": int(round(_float(row["gpus_req"], 0.0) or 0.0)),
            "nodes_req": int(round(_float(row["nodes_req"], 0.0) or 0.0)),
            "cpus_req": int(round(_float(row["cpus_req"], 0.0) or 0.0)),
            "run_minutes": run_sec / 60.0,
            "wait_minutes": wait_min,
        })
    jobs.sort(key=lambda item: item["submit"])
    return tuple(jobs)


def _percentile(values: List[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def eagle_summary() -> Dict[str, Any]:
    jobs = list(eagle_jobs())
    completed = [j for j in jobs if j["status"] == "COMPLETED" and j["run_minutes"] > 0]
    durations = [j["run_minutes"] for j in completed]
    waits = [j["wait_minutes"] for j in jobs]
    status: Dict[str, int] = {}
    for job in jobs:
        status[job["status"]] = status.get(job["status"], 0) + 1
    return {
        "jobs": len(jobs),
        "completed": status.get("COMPLETED", 0),
        "status": status,
        "gpu_jobs": sum(1 for j in jobs if j["gpus_req"] > 0),
        "partitions": len({j["partition"] for j in jobs}),
        "duration_p50": round(_percentile(durations, 0.5), 2),
        "duration_p80": round(_percentile(durations, 0.8), 2),
        "wait_p50": round(_percentile(waits, 0.5), 2),
        "wait_p80": round(_percentile(waits, 0.8), 2),
        "negative_wait": sum(1 for w in waits if w < 0),
        "negative_duration": sum(1 for d in durations if d < 0),
    }


def eagle_backtest(
    min_group: int = 100,
    train_ratio: float = 0.7,
    min_feedback: int = MIN_FEEDBACK_SAMPLES,
    max_factor: float = MAX_CALIBRATION_FACTOR,
) -> Dict[str, Any]:
    """按时间切分训练/测试，在线模拟“先预测、后反馈”的校准过程。

    评测指标是 **P80 覆盖率**（实际耗时 ≤ 预测的比例）与 MAE。
    与项目一致：只对正的平均偏差上浮，≥5 条反馈才生效，系数上限 1.35。
    """
    from collections import defaultdict

    groups: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for job in eagle_jobs():
        if job["status"] != "COMPLETED" or job["run_minutes"] <= 0:
            continue
        groups[(job["partition"], job["gpus_req"])].append(job)

    rows: List[Dict[str, Any]] = []
    total_test = 0
    covered_before = covered_after = 0
    error_before = error_after = 0.0
    test_values: List[Tuple[float, List[float]]] = []

    for (partition, gpus), items in groups.items():
        if len(items) < min_group:
            continue
        items.sort(key=lambda item: item["submit"])
        split = int(len(items) * train_ratio)
        train = [item["run_minutes"] for item in items[:split]]
        test = [item["run_minutes"] for item in items[split:]]
        if len(train) < 20 or len(test) < 10:
            continue

        base = _p80(train)
        feedback: List[float] = []
        factors: List[float] = []
        cov_before = cov_after = 0
        err_before = err_after = 0.0

        for value in test:
            prediction = base
            if len(feedback) >= min_feedback:
                avg_dev = sum((x - base) / base * 100.0 for x in feedback) / len(feedback)
                if avg_dev > 0:
                    factor = min(1.0 + avg_dev / 100.0, max_factor)
                    prediction = round(base * factor, 2)
                    factors.append(factor)
            cov_before += 1 if value <= base else 0
            cov_after += 1 if value <= prediction else 0
            err_before += abs(value - base)
            err_after += abs(value - prediction)
            feedback.append(value)

        n_test = len(test)
        total_test += n_test
        covered_before += cov_before
        covered_after += cov_after
        error_before += err_before
        error_after += err_after
        test_values.append((base, test))

        rows.append({
            "partition": partition,
            "gpus_req": gpus,
            "n": len(items),
            "n_train": len(train),
            "n_test": n_test,
            "p80_train": round(base, 2),
            "avg_deviation_pct": round(
                sum((x - base) / base * 100.0 for x in test) / n_test, 2
            ),
            "coverage_before": round(cov_before / n_test, 4),
            "coverage_after": round(cov_after / n_test, 4),
            "mae_before": round(err_before / n_test, 2),
            "mae_after": round(err_after / n_test, 2),
            "calibration_applied": bool(factors),
            "factor_mean": round(sum(factors) / len(factors), 4) if factors else None,
        })

    if not total_test:
        raise ValueError("Eagle 数据中没有满足分组门槛的作业")

    sweep = []
    for factor in [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.5]:
        covered = 0
        error = 0.0
        count = 0
        for base, test in test_values:
            prediction = base * factor
            covered += sum(1 for value in test if value <= prediction)
            error += sum(abs(value - prediction) for value in test)
            count += len(test)
        sweep.append({
            "factor": factor,
            "coverage": round(covered / count, 4),
            "mae": round(error / count, 2),
        })

    return {
        "groups": sorted(rows, key=lambda item: -item["n"]),
        "n_groups": len(rows),
        "n_test": total_test,
        "coverage_before": round(covered_before / total_test, 4),
        "coverage_after": round(covered_after / total_test, 4),
        "mae_before": round(error_before / total_test, 2),
        "mae_after": round(error_after / total_test, 2),
        "nominal_p80": 0.8,
        "factor_sweep": sweep,
        "min_feedback": min_feedback,
        "max_factor": max_factor,
        "note": (
            "P80 覆盖率接近名义 80% 说明分位数估计本身可用；"
            "主分组平均偏差为负，按项目护栏不下调预测，因此覆盖率不变；"
            "1.35 上限在偏移分组上生效，裕量-误差曲线用于论证该上限。"
        ),
    }


# ============================================================
# 青海官方因子、SPEC 功率与 PUE 敏感性
# ============================================================

@lru_cache(maxsize=1)
def qinghai_rows() -> Tuple[Dict[str, Any], ...]:
    rows = []
    for row in _read_csv(QINGHAI_FILE):
        rows.append({
            "year": int(row["year"]),
            "region": row["region"],
            "indicator": row["indicator"],
            "value": _float(row["value"]),
            "unit": row["unit"],
            "note": row["caliber_note"],
            "source_id": row["source_id"],
            "published_at": row["published_at"],
            "source_title": row["source_title"],
            "source_url": row["source_url"],
        })
    return tuple(rows)


def qinghai_annual_factor(year: int = 2023, region: str = "青海省") -> Dict[str, Any]:
    for row in qinghai_rows():
        if (
            row["year"] == year
            and row["region"] == region
            and "电力平均二氧化碳排放因子" in row["indicator"]
        ):
            return row
    raise ValueError(f"未找到 {year} 年 {region} 的电力平均二氧化碳排放因子")


def qinghai_profile_check(profile_mean: float, year: int = 2023) -> Dict[str, Any]:
    factor = qinghai_annual_factor(year)
    return {
        "year": year,
        "official_factor": factor["value"],
        "unit": factor["unit"],
        "profile_mean": round(profile_mean, 6),
        "ratio": round(profile_mean / factor["value"], 4),
        "within_5pct": abs(profile_mean / factor["value"] - 1.0) <= 0.05,
        "source": factor["source_title"],
        "source_url": factor["source_url"],
        "note": factor["note"],
    }


@lru_cache(maxsize=1)
def spec_power_curve() -> Tuple[Dict[str, float], ...]:
    rows = []
    for row in _read_csv(SPEC_FILE):
        rows.append({
            "target_load": _float(row["target_load"], 0.0) or 0.0,
            "actual_load": _float(row["actual_load"]),
            "avg_power_w": _float(row["avg_power_w"], 0.0) or 0.0,
            "avg_power_kw": _float(row["avg_power_kw"], 0.0) or 0.0,
            "temp_c": _float(row["min_temp_c"]),
        })
    return tuple(rows)


def spec_power_summary() -> Dict[str, Any]:
    curve = spec_power_curve()
    idle = min(curve, key=lambda item: item["target_load"])
    full = max(curve, key=lambda item: item["target_load"])
    return {
        "idle_kw": idle["avg_power_kw"],
        "full_kw": full["avg_power_kw"],
        "ratio": round(full["avg_power_kw"] / idle["avg_power_kw"], 2),
        "points": len(curve),
        "note": "北京 SPEC 测试的单节点 CPU 服务器，不是昇腾 910B；只有负载阶段均值。",
    }


def pue_sensitivity(energy_kwh: float, carbon_kg: float, cost_cny: float, pue: float = 1.15) -> Dict[str, float]:
    """把 IT 能耗换算为含设施 overhead 的能耗（PUE 为公开披露的约值）。"""
    if pue < 1.0:
        raise ValueError("PUE 不能小于 1")
    return {
        "pue": pue,
        "energy_kwh": round(energy_kwh * pue, 6),
        "carbon_kg": round(carbon_kg * pue, 6),
        "cost_cny": round(cost_cny * pue, 6),
    }
