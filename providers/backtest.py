"""进化效果回测：受控漂移场景下，反馈校准对预测与准入决策的影响。

这不是真机数据，而是**受控回测**：
- 基准 P80 = 82 分钟（来自演示历史）；
- 真实耗时围绕 95 分钟波动（约 +15.9% 漂移），模拟“设备换代/负载变化导致系统偏慢”；
- 反馈流按项目规则生效：同规格 5 条起、只对正偏差上浮、系数上限 1.35；
- 指标在独立留出集上计算，避免用反馈样本自评。

真实 Eagle 作业是稳态分布（平均偏差为负），护栏不会下调，因此那边看不到“越用越准”；
那张图在 `providers/official.py` 的 `eagle_backtest()`，作为“基线 P80 可信、护栏不乱动”的对照。
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

BASE_P80 = 82.0
DEADLINE_MINUTES = 90.0
MIN_FEEDBACK = 5
MAX_FACTOR = 1.35

MODERATE = {"mean": 95.0, "sigma": 3.0, "seed": 2026}
SEVERE = {"mean": 130.0, "sigma": 5.0, "seed": 2027}


def _clamp(value: float) -> float:
    return min(400.0, max(1.0, value))


def _sample(mean: float, sigma: float, seed: int, count: int) -> List[float]:
    rng = random.Random(seed)
    return [_clamp(rng.gauss(mean, sigma)) for _ in range(count)]


def _decision_error(prediction: float, actual: float, deadline: float) -> int:
    """准入决策错误：放行了但超期，或拒绝了但本来能按期。"""
    accepted = prediction <= deadline
    if accepted:
        return 1 if actual > deadline else 0
    return 1 if actual <= deadline else 0


def _run_scenario(mean: float, sigma: float, seed: int, n_feedback: int, n_test: int, deadline: float) -> Dict[str, Any]:
    feedback = _sample(mean, sigma, seed, n_feedback)
    test = _sample(mean, sigma, seed + 1000, n_test)

    rows: List[Dict[str, Any]] = []
    for n in range(n_feedback + 1):
        if n < MIN_FEEDBACK:
            factor = 1.0
            prediction = BASE_P80
        else:
            avg_dev = sum((x - BASE_P80) / BASE_P80 * 100.0 for x in feedback[:n]) / n
            factor = min(1.0 + avg_dev / 100.0, MAX_FACTOR) if avg_dev > 0 else 1.0
            prediction = round(BASE_P80 * factor, 1)

        mae = sum(abs(x - prediction) for x in test) / len(test)
        error = sum(_decision_error(prediction, x, deadline) for x in test) / len(test)
        rows.append({
            "n": n,
            "factor": round(factor, 4),
            "prediction": prediction,
            "mae": round(mae, 2),
            "decision_error": round(error, 4),
        })

    return {
        "rows": rows,
        "actual_mean": round(sum(test) / len(test), 2),
        "final_factor": rows[-1]["factor"],
        "final_prediction": rows[-1]["prediction"],
        "mae_before": rows[0]["mae"],
        "mae_after": rows[-1]["mae"],
        "decision_error_before": rows[0]["decision_error"],
        "decision_error_after": rows[-1]["decision_error"],
        "n_feedback": n_feedback,
        "n_test": n_test,
    }


def controlled_slowdown_backtest(
    n_feedback: int = 40,
    n_test: int = 800,
    deadline: float = DEADLINE_MINUTES,
) -> Dict[str, Any]:
    """返回 moderate / severe 两个受控漂移场景的回测结果。"""
    moderate = _run_scenario(MODERATE["mean"], MODERATE["sigma"], MODERATE["seed"], n_feedback, n_test, deadline)
    severe = _run_scenario(SEVERE["mean"], SEVERE["sigma"], SEVERE["seed"], n_feedback, n_test, deadline)
    return {
        "base_p80": BASE_P80,
        "deadline": deadline,
        "min_feedback": MIN_FEEDBACK,
        "max_factor": MAX_FACTOR,
        "moderate": moderate,
        "severe": severe,
        "note": (
            "受控合成漂移（非真机）。真实 Eagle 稳态作业平均偏差为负，"
            "项目护栏不会下调预测；其 P80 覆盖率为 78.2%，作为“基线可信、护栏不乱动”的对照。"
        ),
    }
