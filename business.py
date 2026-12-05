"""
business.py
绿色算力任务准入评估内核。

职责边界：
- 只依赖标准库、history_store 与 providers 契约，不依赖 Streamlit / Eval 界面；
- 一次评估产出完整、自描述的 JSON 凭据，界面层只负责渲染，不重复计算；
- 碳排、电费、绿电占比全部来自同一个“时段积分”函数，避免多套口径互相矛盾。

数据分级（详见 docs/DATA_TRUST.md）：
- 资源、耗时历史、碳强度曲线：synthetic（模拟数据，仅用于演示评估流程）；
- 分时电价：derived（按典型算力枢纽规则假设）；
- 绿电占比：derived（由碳强度单调映射，非实测）。
"""
import json
import logging
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import history_store
from history_store import (
    evidence_snapshot,
    get_calibration_stats,
    query_success_history,
    seed_demo_history,
)
from providers.base import Segment, coverage_issues

logger = logging.getLogger(__name__)

# 中国不实行夏令时，固定 UTC+8 即可，避免依赖系统 tzdata。
# 碳强度日曲线与分时电价都按“北京时间小时”取值：夜间风电、午间光伏的语义
# 只有在本地时钟下才成立；若用 UTC 小时索引，凌晨风电峰会被错配到上午 8 点。
LOCAL_TZ = timezone(timedelta(hours=8), "Asia/Shanghai")

# ============================================================
# 版本与策略配置
# ============================================================
SCHEMA_VERSION = "2.2"
DATA_VERSION = "synthetic+qh-published-v2"
STRATEGY_VERSION = "p80-grid30m-qh-v4"
ADMISSION_POLICY_VERSION = "evidence-gated-admission-v2-adaptive"
RECORD_DIR = Path(__file__).resolve().parent / "records" / "evaluations"

MIN_HISTORY_SAMPLES = 10
CANDIDATE_STEP_MINUTES = 30
# 校准的最小样本量与安全裕量上限：避免 1–2 条噪声改写结论，也避免无限上浮。
MIN_CALIBRATION_SAMPLES = 5
MAX_CALIBRATION_FACTOR = 1.35

# 能源曲线展望窗口：deadline_hours 上限为 48，因此 48 小时恰好覆盖最晚完成时刻。
ENERGY_HORIZON_HOURS = 48

DEFAULT_STRATEGY = "🌱 绿色低碳优先 (最大化移峰消纳波谷绿电)"

# ============================================================
# 演示基准历史数据集（多模型、多卡数、多规模覆盖）
# 注：均为人工构造的基准测试模拟数据，用于计算经验 P80
# ============================================================
DEMO_HISTORY = [
    # --------------------------------------------------------
    # 场景 1：demo_model (8卡, 10,000 items) - 基础标杆用例
    # --------------------------------------------------------
    *[
        {
            "task_type": "batch_inference",
            "model_name": "demo_model",
            "workload_size": 10000,
            "workload_unit": "items",
            "device_type": "SIMULATED_NPU",
            "device_count": 8,
            "duration_minutes": duration,
            "status": "success",
            "data_source": "synthetic",
        }
        for duration in [
            52, 55, 57, 58, 60,
            61, 62, 64, 66, 68,
            70, 72, 74, 76, 80,
            82, 85, 88, 92, 96,
        ]
    ],
    # --------------------------------------------------------
    # 场景 2：deepseek-r1-32b (16卡, 50,000 items) - 对应【用例 4】
    # --------------------------------------------------------
    *[
        {
            "task_type": "batch_inference",
            "model_name": "deepseek-r1-32b",
            "workload_size": 50000,
            "workload_unit": "items",
            "device_type": "SIMULATED_NPU",
            "device_count": 16,
            "duration_minutes": duration,
            "status": "success",
            "data_source": "synthetic",
        }
        for duration in [
            135, 138, 140, 142, 145,
            148, 150, 152, 155, 158,
            160, 162, 165, 168, 172,
            175, 178, 182, 188, 195,
        ]
    ],
    # --------------------------------------------------------
    # 场景 3：qwen2.5-72b (8卡, 20,000 items) - 对应智能体模板
    # --------------------------------------------------------
    *[
        {
            "task_type": "batch_inference",
            "model_name": "qwen2.5-72b",
            "workload_size": 20000,
            "workload_unit": "items",
            "device_type": "SIMULATED_NPU",
            "device_count": 8,
            "duration_minutes": duration,
            "status": "success",
            "data_source": "synthetic",
        }
        for duration in [
            82, 85, 87, 89, 90,
            92, 94, 95, 96, 98,
            100, 102, 105, 108, 110,
            112, 115, 118, 122, 128,
        ]
    ],
]

COMMON_WARNINGS = [
    "NPU 资源与任务历史为人工构造的模拟数据；碳强度曲线的日内形状为演示假设。",
    "P80 是匹配历史样本的经验分位数，不是完成概率或 SLA 保证。",
    "功率采用用户提供的任务总平均功率假设，不是单卡功率。",
    "当前只估算任务运行能耗，不计入等待期能耗和机房 PUE 附加能耗。",
    "未来资源未被预测或预约；延迟启动前必须重新检查资源。",
    "碳排差异、电费差异与绿电占比都是假设条件下的估算，不代表已经实现实际减排或实际结算。",
    "推荐是在所枚举候选中按策略加权选优，不保证连续时间范围内的全局最优。",
    "碳强度曲线年均值锚定青海省 2023 年官方电力平均因子 0.1796 kgCO2/kWh（published），"
    "但日内形状是假设，且不是真实预测。",
    "分时电价为典型算力枢纽规则假设（derived），绿电占比由碳强度单调映射推算（derived），均非实测计量。",
    "公开数据回放（GB 碳时序、Eagle 作业）只用于方法验证，不代表同一昇腾机房的生产闭环。",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ============================================================
# 输入校验
# ============================================================
def finite_number(name: str, value: Any) -> float:
    """只接受有效的有限数值；拒绝布尔值和数字字符串。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name}必须是数值，不能是字符串或布尔值。")

    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name}必须是有效有限数值。") from error

    if not math.isfinite(number):
        raise ValueError(f"{name}必须是有限数值。")

    return number


def positive_integer(name: str, value: Any) -> int:
    """避免将 8.5、True 等值当作有效设备数或任务规模。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}必须是正整数。")

    if value <= 0:
        raise ValueError(f"{name}必须大于 0。")

    return value


def validate_inputs(
    task_type: str,
    model_name: str,
    workload_size: int,
    device_count: int,
    deadline_hours: float,
    max_wait_hours: float,
    power_kw: float,
    schedule_strategy: Optional[str] = DEFAULT_STRATEGY,
    **kwargs: Any,
) -> Dict[str, Any]:
    for name, value in [
        ("任务类型", task_type),
        ("模型名称", model_name),
    ]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}必须是非空字符串。")

    workload_size = positive_integer("任务规模", workload_size)
    device_count = positive_integer("设备数量", device_count)

    deadline_hours = finite_number("截止小时数", deadline_hours)
    max_wait_hours = finite_number("最大等待小时数", max_wait_hours)
    power_kw = finite_number("任务总平均功率", power_kw)

    if not 0 < deadline_hours <= 48:
        raise ValueError("截止时间必须大于 0 且不超过 48 小时。")

    if not 0 <= max_wait_hours <= 48:
        raise ValueError("最大等待时间必须在 0 到 48 小时之间。")

    if power_kw <= 0:
        raise ValueError("任务总平均功率必须大于 0 kW。")

    return {
        "task_type": task_type.strip(),
        "model_name": model_name.strip(),
        "workload_size": workload_size,
        "device_count": device_count,
        "deadline_hours": deadline_hours,
        "max_wait_hours": max_wait_hours,
        "power_kw": power_kw,
        "schedule_strategy": str(schedule_strategy or DEFAULT_STRATEGY).strip(),
    }


# ============================================================
# 资源与历史耗时
# ============================================================
RESOURCE_SNAPSHOT_AVAILABLE_NPU = 32


def query_resources() -> Dict[str, Any]:
    """当前模拟快照不是未来资源承诺，也不是实时监控。"""
    now = utc_now()
    return {
        "status": "ok",
        "available_npu": RESOURCE_SNAPSHOT_AVAILABLE_NPU,
        "device_type": "SIMULATED_NPU",
        "device_label": "华为昇腾 Ascend 910B 算力单元（模拟拓扑）",
        "data_source": "synthetic",
        "data_version": DATA_VERSION,
        "observed_at": now.isoformat(),
        "is_live_monitoring": False,
        "reservation_supported": False,
        "snapshot_note": "常量快照，不是真实集群监控；延迟启动前必须重新检查资源。",
        "warning": "模拟资源快照；延迟启动前需要重新检查资源。",
    }


def nearest_rank(values: List[float], quantile: float) -> float:
    """最近秩经验分位数。"""
    quantile = finite_number("分位数", quantile)

    if not 0 < quantile <= 1:
        raise ValueError("分位数必须大于 0 且不超过 1。")

    if not values:
        raise ValueError("不能对空样本计算分位数。")

    ordered = sorted(
        finite_number("历史耗时", value)
        for value in values
    )

    if ordered[0] <= 0:
        raise ValueError("历史耗时必须大于 0。")

    index = math.ceil(len(ordered) * quantile) - 1
    return ordered[index]


def estimate_duration(
    task_type: str,
    model_name: str,
    workload_size: int,
    device_count: int,
) -> Dict[str, Any]:
    """
    匹配基准成功历史，计算 P50 与 P80 耗时估计。

    实测（measured）样本达到最低门槛时优先作为基准；不足时回退到内置
    synthetic 演示基准，并在 basis 字段中说明当前依据，避免“基准永远是演示数据”。
    """
    # 首次运行初始化历史
    seed_demo_history(DEMO_HISTORY)

    measured_matches = query_success_history(
        task_type=task_type,
        model_name=model_name,
        workload_size=workload_size,
        device_count=device_count,
        device_type="SIMULATED_NPU",
        data_source="measured",
    )
    synthetic_matches = query_success_history(
        task_type=task_type,
        model_name=model_name,
        workload_size=workload_size,
        device_count=device_count,
        device_type="SIMULATED_NPU",
        data_source="synthetic",
    )

    if len(measured_matches) >= MIN_HISTORY_SAMPLES:
        matches = measured_matches
        basis = "measured"
    else:
        matches = synthetic_matches
        basis = "synthetic"

    snapshot = evidence_snapshot(matches)

    base = {
        "sample_count": len(matches),
        "minimum_sample_count": MIN_HISTORY_SAMPLES,
        "method": "exact_match_nearest_rank",
        "basis": basis,
        "data_source": basis,
        "measured_sample_count": len(measured_matches),
        "synthetic_sample_count": len(synthetic_matches),
        "device_type": "SIMULATED_NPU",
        "history_backend": "sqlite",
        **snapshot,
    }

    if len(matches) < MIN_HISTORY_SAMPLES:
        missing = MIN_HISTORY_SAMPLES - len(matches)
        return {
            **base,
            "status": "insufficient_data",
            "additional_samples_needed": missing,
            "warning": (
                f"当前配置匹配成功历史 {len(matches)} 条，"
                f"最低要求 {MIN_HISTORY_SAMPLES} 条，"
                f"还需至少 {missing} 条有效记录。"
                "请在历史数据中心补充对应配置的历史。"
                "系统不跨模型、工作量或设备数量外推。"
            ),
        }

    durations = [row["duration_minutes"] for row in matches]

    if basis == "measured":
        warning = (
            f"结果来自 {len(matches)} 条用户回填的实测样本经验分位数；"
            "实测样本由提交方回填，系统未验证其真实性。"
        )
    else:
        warning = (
            f"结果来自 {len(matches)} 条 synthetic 演示样本的经验分位数，"
            "不是实际设备性能或 SLA 保证。"
        )

    return {
        **base,
        "status": "ok",
        "p50_minutes": nearest_rank(durations, 0.5),
        "p80_minutes": nearest_rank(durations, 0.8),
        "warning": warning,
    }


# ============================================================
# 能源、电价与碳排：单一积分口径
# ============================================================
# 24 小时碳强度**形状**（相对值，无量纲）。
# 形状是演示假设：00:00 与 12:00 为低碳谷（夜间风电、午间光伏），08:00 与 19:00 为高碳峰。
# 绝对水平不再随手拍：把形状缩放到“年均值 = 青海省 2023 年官方电力平均二氧化碳排放因子
# 0.1796 kgCO2/kWh（生态环境部/国家统计局，published）”。这样既保留日内移峰所需的形状，
# 又让绝对碳排量级与青海官方口径一致。
CARBON_SHAPE = [
    0.22, 0.24, 0.30, 0.38, 0.46, 0.55, 0.63, 0.68,
    0.62, 0.52, 0.40, 0.28, 0.22, 0.25, 0.32, 0.44,
    0.55, 0.63, 0.66, 0.68, 0.66, 0.60, 0.50, 0.34,
]

QINGHAI_GRID_FACTOR_YEAR = 2023
QINGHAI_GRID_FACTOR_KG_PER_KWH = 0.1796
QINGHAI_GRID_FACTOR_SOURCE = (
    "生态环境部/国家统计局《2023年电力二氧化碳排放因子》青海省平均因子；"
    "年度值，不能识别日内窗口"
)

CARBON_SHAPE_MEAN = sum(CARBON_SHAPE) / len(CARBON_SHAPE)
CARBON_SCALE = QINGHAI_GRID_FACTOR_KG_PER_KWH / CARBON_SHAPE_MEAN
DAILY_CARBON_PROFILE = [round(value * CARBON_SCALE, 6) for value in CARBON_SHAPE]
CARBON_PROFILE_MEAN = sum(DAILY_CARBON_PROFILE) / len(DAILY_CARBON_PROFILE)

# 分时电价（元/kWh，derived）：按典型算力枢纽峰谷规则假设，不是真实结算电价。
TARIFF_VALLEY = 0.30  # 谷段：23:00–07:00（夜间风电）与 12:00–14:00（午间光伏）
TARIFF_FLAT = 0.68    # 平段
TARIFF_PEAK = 1.15    # 峰段：08:00–11:00 与 18:00–22:00

# 绿电占比（derived）：由碳强度单调映射，不是实测消纳率。
# 阈值随青海年度因子校准后的曲线范围调整（0.085–0.263 kgCO2/kWh）。
GREEN_RATIO_CI_LOW = 0.08
GREEN_RATIO_CI_HIGH = 0.30
GREEN_RATIO_MAX = 95.0
GREEN_RATIO_MIN = 5.0


def get_hourly_tariff(hour: int) -> float:
    """按小时返回分时电价假设（元/kWh）。"""
    hour = int(hour) % 24
    if (23 <= hour or hour < 7) or (12 <= hour < 14):
        return TARIFF_VALLEY
    if (8 <= hour < 11) or (18 <= hour < 22):
        return TARIFF_PEAK
    return TARIFF_FLAT


def green_ratio_from_carbon(carbon_intensity: float) -> float:
    """由碳强度推算绿电占比（derived）。

    这是单调线性映射，仅用于把“低碳”直观地表达成百分比，
    不是绿电计量数据；对外必须标注 derived。
    """
    value = finite_number("碳强度", carbon_intensity)
    span = GREEN_RATIO_CI_HIGH - GREEN_RATIO_CI_LOW
    position = (GREEN_RATIO_CI_HIGH - value) / span
    position = min(1.0, max(0.0, position))
    return round(GREEN_RATIO_MIN + (GREEN_RATIO_MAX - GREEN_RATIO_MIN) * position, 1)


def build_demo_energy(start: datetime, hours: int = ENERGY_HORIZON_HOURS) -> List[Dict[str, Any]]:
    """构造从 start 起逐小时的能源切片（模拟数据），不是真实预测。

    每个切片的碳强度取该切片起始时刻的**北京时间小时**对应日曲线值；
    电价与绿电占比同一切片内保持恒定，保证积分口径一致。
    """
    points = [start + timedelta(hours=index) for index in range(hours)]

    return [
        {
            "start": point,
            "end": point + timedelta(hours=1),
            "carbon_intensity": DAILY_CARBON_PROFILE[point.astimezone(LOCAL_TZ).hour],
            "electricity_price": get_hourly_tariff(point.astimezone(LOCAL_TZ).hour),
            "green_ratio": green_ratio_from_carbon(
                DAILY_CARBON_PROFILE[point.astimezone(LOCAL_TZ).hour]
            ),
            "data_source": "synthetic",
        }
        for point in points
    ]


def require_aware_datetime(name: str, value: Any) -> None:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(f"{name}必须是带时区的 datetime。")


def integrate_window(
    start: datetime,
    end: datetime,
    power_kw: float,
    energy: List[Dict[str, Any]],
) -> Dict[str, float]:
    """对任务区间做分段积分，一次算出电量、碳排、电费与平均绿电占比。

    碳排 = Σ(功率 kW × 重叠时长 h × 该段碳强度 kgCO2/kWh)
    电费 = Σ(功率 kW × 重叠时长 h × 该段电价 元/kWh)
    缺口或重叠直接抛错，由上层转为 energy_data_invalid，绝不插值凑数。
    """
    require_aware_datetime("开始时间", start)
    require_aware_datetime("结束时间", end)

    if end <= start:
        raise ValueError("任务结束时间必须晚于开始时间。")

    power_kw = finite_number("任务总平均功率", power_kw)
    if power_kw <= 0:
        raise ValueError("任务总平均功率必须大于 0。")

    segments = []
    green_complete = True

    for segment in energy:
        try:
            segment_start = segment["start"]
            segment_end = segment["end"]
            intensity = finite_number("碳强度", segment["carbon_intensity"])
        except (KeyError, TypeError) as error:
            raise ValueError("能源分段字段不完整。") from error

        require_aware_datetime("能源开始时间", segment_start)
        require_aware_datetime("能源结束时间", segment_end)

        if segment_end <= segment_start:
            raise ValueError("能源分段结束时间必须晚于开始时间。")

        if intensity < 0:
            raise ValueError("碳强度不能为负数。")

        price = segment.get("electricity_price")
        price = finite_number("电价", price) if price is not None else TARIFF_FLAT
        if price < 0:
            raise ValueError("电价不能为负数。")

        green = segment.get("green_ratio")
        if green is None:
            green_complete = False
        else:
            green = finite_number("绿电占比", green)
            if not 0 <= green <= 100:
                raise ValueError("绿电占比必须在 0 到 100 之间。")

        left = max(start, segment_start)
        right = min(end, segment_end)

        if right > left:
            segments.append((left, right, intensity, price, green))

    segments.sort(key=lambda item: item[0])

    # 覆盖性校验交给数据接入层契约（providers.base），错误信息带本地时区，
    # 便于真实数据接入时快速定位缺口/重叠区间。
    issues = coverage_issues(
        [Segment(left, right, intensity) for left, right, intensity, _, _ in segments],
        start,
        end,
        tolerance=timedelta(0),
    )
    if issues:
        raise ValueError("；".join(issue.message for issue in issues))

    energy_kwh = 0.0
    carbon_kg = 0.0
    cost_cny = 0.0
    green_energy = 0.0

    for left, right, intensity, price, green in segments:
        hours = (right - left).total_seconds() / 3600
        step_kwh = power_kw * hours

        energy_kwh += step_kwh
        carbon_kg += step_kwh * intensity
        cost_cny += step_kwh * price
        if green is not None:
            green_energy += step_kwh * green

    for name, value in (
        ("电量", energy_kwh),
        ("碳排", carbon_kg),
        ("电费", cost_cny),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name}计算超出有效数值范围。")

    return {
        "energy_kwh": energy_kwh,
        "carbon_kg": carbon_kg,
        "cost_cny": cost_cny,
        "avg_green_ratio": (green_energy / energy_kwh) if (green_complete and energy_kwh > 0) else None,
    }


def calculate_carbon(
    start: datetime,
    end: datetime,
    power_kw: float,
    energy: List[Dict[str, Any]],
) -> float:
    """按分段积分计算碳排 (kgCO2)，保留为单指标便捷入口。"""
    return integrate_window(start, end, power_kw, energy)["carbon_kg"]


# ============================================================
# 业务评估与动态自适应校准
# ============================================================
def make_check(code: str, label: str, state: str, detail: str) -> Dict[str, str]:
    return {
        "code": code,
        "label": label,
        "state": state,
        "detail": detail,
    }


def make_admission(
    decision: str,
    reasons: List[str],
    next_actions: List[str],
    checks: List[Dict[str, str]],
) -> Dict[str, Any]:
    labels = {
        "accept": "建议接入",
        "reject": "本次不接入",
        "hold": "暂缓接入",
    }

    return {
        "decision": decision,
        "label": labels[decision],
        "reasons": reasons,
        "next_actions": next_actions,
        "checks": checks,
        "policy_version": ADMISSION_POLICY_VERSION,
        "is_recommendation_only": True,
        "task_submitted": False,
        "resource_reserved": False,
    }


def _calculate_candidate_score(
    carbon: float,
    cost: float,
    wait_minutes: float,
    baseline_carbon: float,
    baseline_cost: float,
    strategy: str,
) -> float:
    """按调度偏好计算候选方案综合惩罚分（越低越优）。

    三个目标都做“相对立即启动”的归一化，避免量纲不同互相压制；
    经济优先分支真正使用电费占比，而不是用碳排冒充电价。
    """
    carbon_ratio = (carbon / baseline_carbon) if baseline_carbon > 0 else 1.0
    cost_ratio = (cost / baseline_cost) if baseline_cost > 0 else 1.0
    wait_ratio = wait_minutes / (24.0 * 60.0)

    if "SLA" in strategy or "敏捷" in strategy:
        return 0.05 * carbon_ratio + 0.10 * cost_ratio + 0.85 * wait_ratio
    if "经济" in strategy or "电价" in strategy:
        return 0.15 * carbon_ratio + 0.75 * cost_ratio + 0.10 * wait_ratio
    return 0.75 * carbon_ratio + 0.10 * cost_ratio + 0.15 * wait_ratio


def _evaluate_validated(inputs: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    """接入评估与绿色启动优化分离，支持历史偏差自适应动态校准。"""
    resource = query_resources()
    available = resource.get("available_npu")
    requested = inputs["device_count"]

    # 1. 资源有效性检查
    if (
        resource.get("status") != "ok"
        or isinstance(available, bool)
        or not isinstance(available, int)
        or available < 0
    ):
        checks = [
            make_check("resources", "当前资源数量", "unknown", "未获得有效资源快照。"),
            make_check("history", "耗时证据", "not_checked", "资源数据异常，本轮未继续检查。"),
            make_check("deadline", "截止时间", "not_checked", "本轮未检查。"),
        ]
        return {
            "status": "resource_data_invalid",
            "resource": resource,
            "admission": make_admission(
                "hold",
                ["资源数据无效，无法验证当前资源是否满足任务申请。"],
                ["恢复有效资源查询后重新评估。"],
                checks,
            ),
            "green_optimization": {"status": "not_evaluated", "reason": "接入评估尚未通过。"},
            "warning": "资源数据无效，暂不自动接入。",
        }

    # 2. 资源容量检查
    if requested > available:
        checks = [
            make_check("resources", "当前资源数量", "fail", f"申请 {requested} 张，当前模拟可用 {available} 张。"),
            make_check("history", "耗时证据", "not_checked", "资源数量检查未通过，本轮未继续检查。"),
            make_check("deadline", "截止时间", "not_checked", "本轮未检查。"),
        ]
        return {
            "status": "resource_insufficient",
            "resource": resource,
            "admission": make_admission(
                "reject",
                [
                    f"当前申请 {requested} 张模拟 NPU，可用数量为 {available} 张。",
                    "当前策略不在资源不足时接受任务。",
                ],
                [
                    "资源变化后重新提交评估。",
                    "如修改设备数量，必须重新评估耗时和截止时间。",
                ],
                checks,
            ),
            "green_optimization": {"status": "not_evaluated", "reason": "当前资源数量不足。"},
            "warning": "仅针对当前资源快照，不预测未来资源。",
        }

    resource_check = make_check(
        "resources",
        "当前资源数量",
        "pass",
        f"申请 {requested} 张，当前模拟可用 {available} 张（常量快照，非实时监控）。",
    )

    # 3. 耗时基准评估
    estimate = estimate_duration(
        inputs["task_type"],
        inputs["model_name"],
        inputs["workload_size"],
        inputs["device_count"],
    )

    if estimate.get("status") != "ok":
        checks = [
            resource_check,
            make_check(
                "history",
                "耗时证据",
                "unknown",
                f'匹配样本 {estimate.get("sample_count", 0)} 条，最低要求 {MIN_HISTORY_SAMPLES} 条。',
            ),
            make_check("deadline", "截止时间", "not_checked", "缺少耗时证据，无法验证截止时间。"),
        ]
        return {
            "status": "insufficient_data",
            "resource": resource,
            "estimate": estimate,
            "admission": make_admission(
                "hold",
                [
                    "当前模拟资源数量检查通过。",
                    "缺少足够的匹配历史，无法估计任务耗时。",
                    "按证据不足不自动接入的策略，本次暂缓接入。",
                ],
                [
                    "补充相同任务配置的有效历史记录后重新评估。",
                    "或先开展代表性基准测试，验证耗时估计依据。",
                    "若只验证演示流程，可手动使用内置演示配置。",
                ],
                checks,
            ),
            "green_optimization": {"status": "not_evaluated", "reason": "缺少耗时估计，无法计算完整运行区间。"},
            "warning": estimate.get("warning", "历史不足，暂缓接入；不代表任务实际不可执行。"),
        }

    # --------------------------------------------------------
    # 4. 可进化闭环：实测偏差自适应校准 (Dynamic Calibration)
    # --------------------------------------------------------
    raw_p80 = float(estimate["p80_minutes"])
    effective_duration_minutes = raw_p80
    calibration_info: Dict[str, Any] = {
        "applied": False,
        "raw_p80_minutes": raw_p80,
        "calibrated_duration_minutes": raw_p80,
        "factor": 1.0,
        "clamped": False,
        "avg_deviation_pct": 0.0,
        "feedback_samples_used": 0,
        "basis": estimate.get("basis", "synthetic"),
        "minimum_samples": MIN_CALIBRATION_SAMPLES,
        "max_factor": MAX_CALIBRATION_FACTOR,
    }

    if estimate.get("basis") == "measured":
        # 基准本身已由实测样本得出，再乘偏差系数会重复计入同一偏差。
        calibration_info["reason"] = (
            "当前配置已具备足够实测基准，直接采用实测分位数，不再叠加偏差校准。"
        )
    else:
        try:
            stats = get_calibration_stats(
                task_type=inputs["task_type"],
                model_name=inputs["model_name"],
                device_count=inputs["device_count"],
                workload_size=inputs["workload_size"],
            )
            sample_count = int(stats.get("sample_count") or 0)
            avg_dev_pct = float(stats.get("avg_deviation_pct") or 0.0)
            calibration_info["feedback_samples_used"] = sample_count

            if sample_count >= MIN_CALIBRATION_SAMPLES and avg_dev_pct > 0:
                raw_factor = 1.0 + avg_dev_pct / 100.0
                factor = min(raw_factor, MAX_CALIBRATION_FACTOR)
                calibrated_minutes = round(raw_p80 * factor, 1)
                effective_duration_minutes = calibrated_minutes
                clamped = raw_factor > MAX_CALIBRATION_FACTOR
                calibration_info.update({
                    "applied": True,
                    "calibrated_duration_minutes": calibrated_minutes,
                    "factor": round(factor, 4),
                    "clamped": clamped,
                    "avg_deviation_pct": round(avg_dev_pct, 2),
                    "reason": (
                        f"实测闭环校准：同任务同规格 {sample_count} 条反馈平均偏慢 "
                        f"{avg_dev_pct:.1f}%，安全裕量系数 {factor:.3f}"
                        + ("（已达上限，按上限截断）" if clamped else "")
                        + f"，校准后耗时 {calibrated_minutes} 分钟。"
                    ),
                })
            elif sample_count < MIN_CALIBRATION_SAMPLES:
                calibration_info["reason"] = (
                    f"闭环样本 {sample_count} 条，未达 {MIN_CALIBRATION_SAMPLES} 条门槛，沿用基准 P80。"
                )
            else:
                calibration_info["reason"] = (
                    f"闭环样本平均偏差 {avg_dev_pct:.1f}% 非正，无需上浮安全裕量。"
                )
        except Exception as exc:
            logger.warning("Dynamic deviation calibration bypassed: %s", exc)

    duration = timedelta(minutes=effective_duration_minutes)
    deadline = now + timedelta(hours=inputs["deadline_hours"])
    earliest_finish = now + duration

    detail_str = f'匹配基准样本 {estimate["sample_count"]} 条，P80 为 {raw_p80} 分钟。'
    if calibration_info["applied"]:
        detail_str += f' (已触发实测偏差动态校准：预估按 {effective_duration_minutes} 分钟计算)'

    history_check = make_check(
        "history",
        "耗时证据与闭环校准",
        "pass",
        detail_str,
    )

    # --------------------------------------------------------
    # 5. 截止时间检查
    # --------------------------------------------------------
    if earliest_finish > deadline:
        checks = [
            resource_check,
            history_check,
            make_check(
                "deadline",
                "截止时间",
                "fail",
                (
                    f"按评估预估需要 {effective_duration_minutes} 分钟，"
                    f'允许时间为 {inputs["deadline_hours"] * 60:g} 分钟。'
                ),
            ),
        ]
        return {
            "status": "deadline_infeasible",
            "resource": resource,
            "estimate": estimate,
            "calibration": calibration_info,
            "deadline": deadline.isoformat(),
            "earliest_estimated_finish": earliest_finish.isoformat(),
            "admission": make_admission(
                "reject",
                [
                    "当前模拟资源数量检查通过，耗时证据充足。",
                    f"按预估时长 ({effective_duration_minutes} 分钟) 计算，立即启动仍无法满足截止时间。",
                    "当前接入策略要求估计完成时间不晚于截止时间。",
                ],
                [
                    "放宽截止时间后重新评估。",
                    "若调整工作量、模型或设备数量，需重新验证耗时。",
                ],
                checks,
            ),
            "green_optimization": {
                "status": "not_evaluated",
                "reason": "按当前估计，截止时间不满足接入策略。",
            },
            "warning": "这是基于经验 P80 及实测闭环的策略判断，不是实际运行必然超时的保证。",
        }

    # --------------------------------------------------------
    # 6. 接入评估通过
    # --------------------------------------------------------
    checks = [
        resource_check,
        history_check,
        make_check(
            "deadline",
            "截止时间",
            "pass",
            f"按当前预估 ({effective_duration_minutes} 分钟)，立即启动可在截止时间内完成。",
        ),
    ]

    admission_reasons = [
        "当前模拟资源数量满足申请。",
        "匹配历史样本满足当前耗时评估要求。",
        f"按预估耗时 ({effective_duration_minutes} 分钟)，立即启动满足截止时间。",
    ]
    if calibration_info["applied"]:
        admission_reasons.append(calibration_info["reason"])

    admission = make_admission(
        "accept",
        admission_reasons,
        [
            "实际调度前重新检查资源并完成资源分配。",
            "若采用延迟方案，必须在启动前重新评估资源可用性。",
        ],
        checks,
    )

    common = {
        "resource": resource,
        "estimate": estimate,
        "calibration": calibration_info,
        "deadline": deadline.isoformat(),
        "earliest_estimated_finish": earliest_finish.isoformat(),
        "admission": admission,
    }

    # --------------------------------------------------------
    # 7. 绿色启动优化与策略加权排程
    # --------------------------------------------------------
    latest_start = min(
        now + timedelta(hours=inputs["max_wait_hours"]),
        deadline - duration,
    )

    starts = [now]
    candidate = now + timedelta(minutes=CANDIDATE_STEP_MINUTES)
    while candidate <= latest_start:
        starts.append(candidate)
        candidate += timedelta(minutes=CANDIDATE_STEP_MINUTES)

    if latest_start > starts[-1]:
        starts.append(latest_start)

    strategy = inputs.get("schedule_strategy", DEFAULT_STRATEGY)
    plans = []

    try:
        energy = build_demo_energy(now, hours=ENERGY_HORIZON_HOURS)
        for index, start in enumerate(starts):
            finish = start + duration
            metrics = integrate_window(start, finish, inputs["power_kw"], energy)
            wait_minutes = (start - now).total_seconds() / 60

            plans.append({
                "plan_id": f"plan-{index:03d}",
                "start": start.isoformat(),
                "finish": finish.isoformat(),
                "wait_minutes": round(wait_minutes, 6),
                "estimated_duration_minutes": effective_duration_minutes,
                "estimated_energy_kwh": round(metrics["energy_kwh"], 6),
                "estimated_carbon_kg": round(metrics["carbon_kg"], 6),
                "estimated_cost_cny": round(metrics["cost_cny"], 6),
                "avg_green_ratio": (
                    round(metrics["avg_green_ratio"], 3)
                    if metrics["avg_green_ratio"] is not None
                    else None
                ),
                "deadline_satisfied": finish <= deadline,
                "wait_limit_satisfied": start <= now + timedelta(hours=inputs["max_wait_hours"]),
                "resource_condition": (
                    "current_snapshot_only"
                    if start == now
                    else "requires_recheck_before_start"
                ),
            })

    except ValueError as error:
        return {
            **common,
            "status": "energy_data_invalid",
            "green_optimization": {
                "status": "unavailable",
                "reason": str(error),
                "fallback": "保留立即启动的资源/耗时可行性结论，不提供碳排、电费比较或绿色启动推荐。",
            },
            "warning": f"接入评估通过，但绿色启动优化不可用：{error}",
        }

    baseline = plans[0]
    baseline_carbon = baseline["estimated_carbon_kg"]
    baseline_cost = baseline["estimated_cost_cny"]

    # 根据选定策略加权寻优
    best_index = min(
        range(len(plans)),
        key=lambda i: (
            _calculate_candidate_score(
                plans[i]["estimated_carbon_kg"],
                plans[i]["estimated_cost_cny"],
                plans[i]["wait_minutes"],
                baseline_carbon,
                baseline_cost,
                strategy,
            ),
            plans[i]["estimated_carbon_kg"],
            i,
        ),
    )

    recommended = plans[best_index]
    carbon_difference = baseline_carbon - recommended["estimated_carbon_kg"]
    carbon_ratio = (carbon_difference / baseline_carbon) if baseline_carbon > 0 else 0.0
    cost_difference = baseline_cost - recommended["estimated_cost_cny"]
    cost_ratio = (cost_difference / baseline_cost) if baseline_cost > 0 else 0.0

    return {
        **common,
        "status": "ok",
        "baseline": baseline,
        "recommended": recommended,
        "plans": plans,
        "candidate_count": len(plans),
        "strategy_applied": strategy,
        "estimated_carbon_difference_kg": round(carbon_difference, 6),
        "estimated_carbon_difference_ratio": round(carbon_ratio, 6),
        "estimated_carbon_difference_percent": round(carbon_ratio * 100, 4),
        "estimated_cost_difference_cny": round(cost_difference, 6),
        "estimated_cost_difference_ratio": round(cost_ratio, 6),
        "estimated_cost_difference_percent": round(cost_ratio * 100, 4),
        "baseline_avg_green_ratio": baseline.get("avg_green_ratio"),
        "recommended_avg_green_ratio": recommended.get("avg_green_ratio"),
        "green_optimization": {
            "status": "available",
            "reason": f"已完成基于【{strategy}】偏好的多窗口排程寻优。",
            "delayed_start_requires_resource_recheck": True,
        },
        "recommendation_reason": (
            "接入评估通过。在满足截止时间与等待上限的候选窗口中，"
            f"依据【{strategy}】加权策略选择综合最优时隙；"
            "若推荐延迟方案，届时仍须以集群实时可用资源为执行前提。"
        ),
        "candidate_generation": {
            "method": "fixed_grid_plus_latest_start",
            "step_minutes": CANDIDATE_STEP_MINUTES,
            "includes_immediate_start": True,
            "includes_latest_start": True,
            "continuous_global_optimum_guaranteed": False,
        },
        "energy_series": [
            {
                "start": row["start"].isoformat(),
                "end": row["end"].isoformat(),
                "carbon_intensity": row["carbon_intensity"],
                "electricity_price": row["electricity_price"],
                "green_ratio": row["green_ratio"],
            }
            for row in energy
        ],
    }


def _result_metadata(now: datetime, inputs: Dict[str, Any], basis: str) -> Dict[str, Any]:
    """组装版本、假设与数据可信度说明。"""
    return {
        "admission_policy_version": ADMISSION_POLICY_VERSION,
        "evaluated_at": now.isoformat(),
        "schema_version": SCHEMA_VERSION,
        "data_version": DATA_VERSION,
        "strategy_version": STRATEGY_VERSION,
        "data_source": "synthetic",
        "is_simulation": True,
        "inputs": inputs,
        "warnings": list(COMMON_WARNINGS),
        "data_trust": {
            "resource": {"kind": "synthetic", "note": "常量快照，非实时监控"},
            "duration": {"kind": basis, "note": "经验分位数；measured 为用户回填且未核验"},
            "carbon_curve": {
                "kind": "derived",
                "shape": "synthetic_diurnal_shape",
                "annual_mean_kg_per_kwh": round(CARBON_PROFILE_MEAN, 6),
                "anchor": {
                    "kind": "published",
                    "year": QINGHAI_GRID_FACTOR_YEAR,
                    "factor_kg_per_kwh": QINGHAI_GRID_FACTOR_KG_PER_KWH,
                    "source": QINGHAI_GRID_FACTOR_SOURCE,
                },
                "note": "日内形状为演示假设；年均值按青海官方因子缩放，不是真实预测",
            },
            "electricity_price": {"kind": "derived", "note": "典型算力枢纽峰谷规则假设"},
            "green_ratio": {
                "kind": "derived",
                "formula": "由碳强度在 0.08–0.30 kgCO2/kWh 区间线性映射到 95%–5%",
            },
        },
        "assumptions": {
            "duration_basis": "historical_empirical_p80_with_feedback_calibration",
            "power_basis": "user_supplied_total_average_kw",
            "power_constant_during_execution": True,
            "waiting_energy_included": False,
            "facility_overhead_included": False,
            "future_resource_availability_verified": False,
            "carbon_curve_phase": "bucket_intensity_by_wall_clock_hour",
            "task_submitted": False,
            "resource_reserved": False,
            "schedule_strategy": inputs.get("schedule_strategy"),
        },
    }


# ============================================================
# 记录保存与对外接口
# ============================================================

def save_evaluation(result: Dict[str, Any]) -> Dict[str, Any]:
    """保存评估记录为 JSON 文件，支持原子写入。"""
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    filename = f'{result["evaluation_id"]}.json'
    target = RECORD_DIR / filename

    document = dict(result)
    document["record"] = {"status": "saved", "filename": filename}

    payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=RECORD_DIR,
            prefix=".evaluation-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, target)
        return document["record"]
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def evaluate_task(
    task_type: str,
    model_name: str,
    workload_size: int,
    device_count: int,
    deadline_hours: float,
    max_wait_hours: float,
    power_kw: float,
    schedule_strategy: Optional[str] = DEFAULT_STRATEGY,
    dry_run: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """主评估接口：完成输入校验、接入决策、实测自适应校准和绿色排程计算。

    dry_run=True 时只做计算、不生成评估单号、不落盘，用于“反事实 what-if”推演，
    避免仿真动作污染真实审计凭据与偏差统计。
    """
    inputs = validate_inputs(
        task_type=task_type,
        model_name=model_name,
        workload_size=workload_size,
        device_count=device_count,
        deadline_hours=deadline_hours,
        max_wait_hours=max_wait_hours,
        power_kw=power_kw,
        schedule_strategy=schedule_strategy,
        **kwargs,
    )

    now = utc_now()
    result = _evaluate_validated(inputs, now)

    basis = (result.get("estimate") or {}).get("basis", "synthetic")
    result.update(_result_metadata(now, inputs, basis))

    if dry_run:
        result.update({
            "evaluation_id": None,
            "is_dry_run": True,
            "record": {"status": "not_saved", "reason": "dry_run"},
        })
        return result

    result.update({
        "evaluation_id": f"eval-{uuid4().hex}",
        "is_dry_run": False,
    })

    try:
        result["record"] = save_evaluation(result)
    except (OSError, ValueError, TypeError) as error:
        result["record"] = {"status": "failed", "error_type": type(error).__name__}
        result["warnings"].append("本次评估已完成，但记录保存失败；请检查目录权限或磁盘空间。")

    return result


def simulate_changes(base_inputs: Dict[str, Any], changes: Dict[str, Any]) -> Dict[str, Any]:
    """按给定参数改动做一次不落盘的 what-if 评估。

    只允许改动 7 个业务参数；未知字段忽略，避免界面把展示字段写回业务输入。
    返回结果带有真实的 status / admission，供前端如实展示“改参数后是否真的翻转”，
    而不是由界面编造一个“预计可节省 35%”的结论。
    """
    allowed = {
        "task_type",
        "model_name",
        "workload_size",
        "device_count",
        "deadline_hours",
        "max_wait_hours",
        "power_kw",
        "schedule_strategy",
    }
    merged = {key: value for key, value in base_inputs.items() if key in allowed}
    merged.update({key: value for key, value in changes.items() if key in allowed})

    return evaluate_task(dry_run=True, **merged)


def submit_execution_feedback(
    *,
    evaluation_id: Optional[str] = None,
    actual_duration_min: float,
    actual_power_kw: Optional[float] = None,
    status: str = "success",
    task_type: Optional[str] = None,
    model_name: Optional[str] = None,
    device_count: Optional[int] = None,
    device_type: str = "SIMULATED_NPU",
    estimated_duration_min: Optional[float] = None,
    deadline_hours: Optional[float] = None,
    workload_size: Optional[int] = None,
    actual_start: Optional[str] = None,
) -> Dict[str, Any]:
    """
    提交任务实际运行指标，比对事前评估并记录偏差闭环。

    偏差一律相对**原始 P80** 计算，避免与已校准耗时互相抵消；
    若提供 evaluation_id，还会自动带出任务类型、模型、卡数、工作量、
    截止时间、评估时刻与推荐启动时刻，用于 SLA 判定与实测基准回写。
    """
    inputs_data: Dict[str, Any] = {}
    estimate_data: Dict[str, Any] = {}
    calibration_data: Dict[str, Any] = {}
    evaluated_at: Optional[str] = None
    planned_start: Optional[str] = None

    if evaluation_id:
        record_file = RECORD_DIR / f"{evaluation_id}.json"
        if record_file.exists():
            try:
                data = json.loads(record_file.read_text(encoding="utf-8"))
                inputs_data = data.get("inputs") or {}
                estimate_data = data.get("estimate") or {}
                calibration_data = data.get("calibration") or {}
                evaluated_at = data.get("evaluated_at")
                planned_start = (data.get("recommended") or {}).get("start")

                task_type = task_type or inputs_data.get("task_type")
                model_name = model_name or inputs_data.get("model_name")
                device_count = device_count or inputs_data.get("device_count")
                deadline_hours = deadline_hours or inputs_data.get("deadline_hours")
                workload_size = workload_size or inputs_data.get("workload_size")
            except Exception as e:
                logger.warning("Failed to parse evaluation file %s: %s", record_file, e)

    raw_p80 = estimate_data.get("p80_minutes")
    if estimated_duration_min is not None:
        raw_p80 = estimated_duration_min
    if raw_p80 is None:
        raw_p80 = calibration_data.get("raw_p80_minutes")

    if not task_type or not model_name or not device_count:
        raise ValueError(
            "缺少任务关键元数据（task_type, model_name, device_count）。"
            "请确认 evaluation_id 有效或显式传入对应参数。"
        )

    return history_store.record_execution_feedback(
        evaluation_id=evaluation_id,
        task_type=task_type,
        model_name=model_name,
        device_type=device_type,
        device_count=device_count,
        workload_size=workload_size,
        actual_duration_min=actual_duration_min,
        raw_p80_minutes=raw_p80,
        estimated_duration_min=raw_p80,
        calibrated_duration_minutes=calibration_data.get("calibrated_duration_minutes"),
        calibration_factor=calibration_data.get("factor"),
        actual_power_kw=actual_power_kw,
        deadline_hours=deadline_hours,
        actual_start=actual_start,
        evaluated_at=evaluated_at,
        planned_start=planned_start,
        status=status,
    )


def get_model_deviation_analytics(
    model_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    获取模型的历史预测偏差分析统计（样本量、平均偏差百分比、最大超时风险等）。
    """
    return history_store.get_model_deviation_summary(model_name=model_name)
