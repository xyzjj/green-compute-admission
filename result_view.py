"""
result_view.py
结果渲染层：只负责把 business 返回的自描述 JSON 画出来，不重复做业务计算。

三条硬约束：
1. 单一数据源：碳排、电费、绿电占比、候选窗口全部取自 result["plans"] /
   baseline / recommended，界面不再自建第二套能源模型；
2. 单位统一：碳强度内部统一为 kgCO2/kWh，画图时才换算成 gCO2/kWh；
3. 不夸大：不生成虚假认证、虚假签名、虚构“预计节省 35%”，
   反事实建议必须由真实的 dry-run 评估结果支撑。
"""
import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import business

PREFERENCE_LABELS = {
    "balanced": "⚖️ 算电协同均衡 (成本/碳排/时延兼顾)",
    "cost_first": "💰 经济降本优先 (分时电价谷段)",
    "carbon_first": "🌱 绿电低碳优先 (低碳窗口)",
    "sla_first": "⚡ SLA 敏捷优先 (最小等待)",
}

PREFERENCE_WEIGHTS = {
    "balanced": (0.40, 0.40, 0.20),
    "cost_first": (0.75, 0.15, 0.10),
    "carbon_first": (0.15, 0.75, 0.10),
    "sla_first": (0.10, 0.10, 0.80),
}

STATE_LABELS = {
    "pass": "通过",
    "fail": "未通过",
    "unknown": "证据不足",
    "not_checked": "未检查",
}

DECISION_LABELS = {
    "accept": "建议接入",
    "reject": "本次不接入",
    "hold": "暂缓接入",
}


def _format_datetime(val: Any) -> str:
    """时间统一按北京时间（UTC+8）展示；凭据内仍保存 UTC 时间戳。"""
    if isinstance(val, datetime):
        parsed = val
    elif isinstance(val, str) and val.strip():
        try:
            parsed = datetime.fromisoformat(val.replace("Z", "+00:00"))
        except Exception:
            return val
    else:
        return "—"

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=business.LOCAL_TZ)
    return parsed.astimezone(business.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")


def _fmt_ratio(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def _strategy_to_preference(strategy: Any) -> str:
    text = str(strategy or "")
    if "SLA" in text or "敏捷" in text:
        return "sla_first"
    if "经济" in text or "电价" in text:
        return "cost_first"
    if "绿色" in text or "低碳" in text:
        return "carbon_first"
    return "balanced"


# =========================================================================
# 候选集：直接来自 business.plans，不再另建能源模型
# =========================================================================

def build_candidates(result: Mapping) -> List[Dict[str, Any]]:
    """把 business 的候选窗口转换成图表用的候选点。"""
    plans = result.get("plans") if isinstance(result, Mapping) else None
    if not isinstance(plans, list):
        return []

    candidates = []
    for plan in plans:
        if not isinstance(plan, Mapping):
            continue
        candidates.append({
            "plan_id": plan.get("plan_id"),
            "start": plan.get("start"),
            "finish": plan.get("finish"),
            "wait_hours": round(float(plan.get("wait_minutes") or 0.0) / 60.0, 3),
            "cost_cny": float(plan.get("estimated_cost_cny") or 0.0),
            "carbon_kg": float(plan.get("estimated_carbon_kg") or 0.0),
            "energy_kwh": float(plan.get("estimated_energy_kwh") or 0.0),
            "green_ratio": (
                float(plan["avg_green_ratio"])
                if plan.get("avg_green_ratio") is not None
                else None
            ),
            "deadline_satisfied": bool(plan.get("deadline_satisfied")),
            "is_engine_recommended": plan.get("plan_id") == (result.get("recommended") or {}).get("plan_id"),
            "tag": (
                "立即启动"
                if float(plan.get("wait_minutes") or 0.0) == 0
                else f"等待 {float(plan.get('wait_minutes') or 0.0) / 60.0:.1f} h"
            ),
        })

    return candidates


def mark_pareto(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """对 (电费, 碳排, 等待) 三目标做非支配筛选。"""
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other is cand:
                continue
            no_worse = (
                other["cost_cny"] <= cand["cost_cny"] + 1e-9
                and other["carbon_kg"] <= cand["carbon_kg"] + 1e-9
                and other["wait_hours"] <= cand["wait_hours"] + 1e-9
            )
            strictly_better = (
                other["cost_cny"] < cand["cost_cny"] - 1e-9
                or other["carbon_kg"] < cand["carbon_kg"] - 1e-9
                or other["wait_hours"] < cand["wait_hours"] - 1e-9
            )
            if no_worse and strictly_better:
                dominated = True
                break
        cand["is_pareto"] = not dominated
    return candidates


def select_best_candidate_by_preference(
    candidates: List[Dict[str, Any]],
    preference: str,
) -> Dict[str, Any]:
    """在同一候选集上按偏好重排（不改变准入结论，也不新增候选）。"""
    if not candidates:
        return {}

    weights = PREFERENCE_WEIGHTS.get(preference, PREFERENCE_WEIGHTS["balanced"])

    if len(candidates) == 1:
        candidate = dict(candidates[0])
        candidate["preference_score"] = 0.0
        return candidate

    min_cost = min(c["cost_cny"] for c in candidates)
    max_cost = max(c["cost_cny"] for c in candidates)
    min_carb = min(c["carbon_kg"] for c in candidates)
    max_carb = max(c["carbon_kg"] for c in candidates)
    min_wait = min(c["wait_hours"] for c in candidates)
    max_wait = max(c["wait_hours"] for c in candidates)

    def normalize(value, low, high):
        return (value - low) / (high - low) if (high - low) > 1e-9 else 0.0

    best = None
    for cand in candidates:
        score = (
            weights[0] * normalize(cand["cost_cny"], min_cost, max_cost)
            + weights[1] * normalize(cand["carbon_kg"], min_carb, max_carb)
            + weights[2] * normalize(cand["wait_hours"], min_wait, max_wait)
        )
        cand["preference_score"] = score
        if best is None or score < best["preference_score"]:
            best = cand

    return best


# =========================================================================
# 图表
# =========================================================================

def render_pareto_frontier_chart(
    candidates: List[Dict[str, Any]],
    selected: Dict[str, Any],
    baseline: Dict[str, Any],
) -> None:
    if not candidates:
        return

    df = pd.DataFrame(candidates)
    pareto_df = df[df["is_pareto"]].sort_values("cost_cny")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["cost_cny"],
        y=df["carbon_kg"],
        mode="markers",
        name="全部候选窗口",
        marker=dict(size=9, color="#94a3b8", opacity=0.65),
        text=[
            f"{row['tag']}<br>开始 {_format_datetime(row['start'])}"
            f"<br>电费 ¥{row['cost_cny']:.3f}<br>碳排 {row['carbon_kg']:.3f} kg"
            for _, row in df.iterrows()
        ],
        hoverinfo="text",
    ))
    fig.add_trace(go.Scatter(
        x=pareto_df["cost_cny"],
        y=pareto_df["carbon_kg"],
        mode="lines+markers",
        name="Pareto 非支配解",
        line=dict(color="#10b981", width=2, dash="dash"),
        marker=dict(size=13, color="#059669", symbol="diamond"),
        text=[
            f"Pareto：{row['tag']}<br>电费 ¥{row['cost_cny']:.3f}"
            f"<br>碳排 {row['carbon_kg']:.3f} kg<br>等待 {row['wait_hours']:.2f} h"
            for _, row in pareto_df.iterrows()
        ],
        hoverinfo="text",
    ))
    if baseline:
        fig.add_trace(go.Scatter(
            x=[baseline["cost_cny"]],
            y=[baseline["carbon_kg"]],
            mode="markers+text",
            name="基线：立即启动",
            marker=dict(size=15, color="#ef4444", symbol="x"),
            text=["立即启动"],
            textposition="top right",
            hoverinfo="text",
        ))
    if selected:
        fig.add_trace(go.Scatter(
            x=[selected["cost_cny"]],
            y=[selected["carbon_kg"]],
            mode="markers+text",
            name="当前偏好选中",
            marker=dict(size=18, color="#2563eb", symbol="star"),
            text=[f"当前偏好：{selected['tag']}"],
            textposition="bottom left",
            hoverinfo="text",
        ))

    fig.update_layout(
        title="算电协同候选窗口权衡（电费 vs 碳排，点大小相同；等待时长见悬停）",
        xaxis=dict(title="估算电费支出 (元)", showgrid=True),
        yaxis=dict(title="估算碳排放 (kgCO2)", showgrid=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    st.plotly_chart(fig, width="stretch")


def render_energy_dual_axis_chart(energy_series: List[Dict[str, Any]]) -> None:
    if not energy_series:
        return

    rows = []
    for item in energy_series:
        rows.append({
            "时间": _format_datetime(item.get("start")),
            "碳强度_g": float(item.get("carbon_intensity") or 0.0) * 1000.0,
            "电价": float(item.get("electricity_price") or 0.0),
            "绿电占比": item.get("green_ratio"),
        })
    df = pd.DataFrame(rows)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["时间"],
        y=df["碳强度_g"],
        name="碳强度 (gCO2/kWh)",
        line=dict(color="#10b981", width=2.5),
        yaxis="y1",
    ))
    fig.add_trace(go.Bar(
        x=df["时间"],
        y=df["电价"],
        name="分时电价假设 (元/kWh, derived)",
        marker_color="rgba(245, 158, 11, 0.45)",
        yaxis="y2",
    ))
    fig.update_layout(
        title="未来 48 小时碳强度与分时电价假设（北京时间；模拟 + 推算，非真实预测）",
        xaxis=dict(title="时间（北京时间）"),
        yaxis=dict(title="碳强度 (gCO2/kWh)", side="left", showgrid=True),
        yaxis2=dict(
            title="电价 (元/kWh)",
            side="right",
            overlaying="y",
            showgrid=False,
            range=[0, 1.5],
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    st.plotly_chart(fig, width="stretch")


# =========================================================================
# 准入、校准与上下文
# =========================================================================

def render_evaluation_context(result: Mapping) -> None:
    if not isinstance(result, Mapping):
        return

    pending_banner = st.session_state.pop("remediation_banner", None)
    if pending_banner:
        st.success(pending_banner, icon="🪄")

    parts = []
    for label, key in [
        ("评估编号", "evaluation_id"),
        ("数据版本", "data_version"),
        ("策略版本", "strategy_version"),
        ("准入策略", "admission_policy_version"),
    ]:
        value = result.get(key)
        if value:
            parts.append(f"{label}：`{value}`")

    record = result.get("record", {})
    if isinstance(record, Mapping) and record.get("status") == "saved":
        parts.append(f'凭据文件：`{record.get("filename", "")}`')

    if parts:
        st.caption(" ｜ ".join(parts))

    if result.get("is_dry_run"):
        st.info("这是 what-if 仿真结果：不生成评估单号、不写入审计凭据，也不会进入偏差统计。")

    if isinstance(record, Mapping) and record.get("status") == "failed":
        st.warning("评估结果已产生，但本地凭据保存失败。请检查存储权限与磁盘空间。")


def render_calibration_card(result: Mapping) -> None:
    if not isinstance(result, Mapping):
        return

    calibration = result.get("calibration")
    if not isinstance(calibration, Mapping):
        return

    if calibration.get("applied"):
        st.info(
            "🔄 **已触发基于历史实测偏差的安全裕量校准**\n\n"
            f"- 基准经验 P80：`{calibration.get('raw_p80_minutes')}` 分钟\n"
            f"- 同规格闭环样本：`{calibration.get('feedback_samples_used')}` 条，"
            f"平均偏慢 `{calibration.get('avg_deviation_pct')}%`\n"
            f"- 校准后耗时：**`{calibration.get('calibrated_duration_minutes')}` 分钟**"
            f"（系数 `{calibration.get('factor')}`"
            f"{'，已达上限截断' if calibration.get('clamped') else ''}）\n\n"
            f"说明：{calibration.get('reason')}",
            icon="🛡️",
        )
    else:
        reason = calibration.get("reason")
        if reason:
            st.caption(f"闭环校准未生效：{reason}")


def render_admission(result: Mapping) -> None:
    if not isinstance(result, Mapping):
        return

    admission = result.get("admission")
    if not isinstance(admission, Mapping):
        st.warning("当前结果缺少 admission 字段，无法给出接入建议。")
        return

    decision = admission.get("decision")
    messages = {
        "accept": "✅ 准入决策：建议接入",
        "reject": "⛔ 准入决策：本次不接入",
        "hold": "⏸ 准入决策：暂缓接入",
    }
    title = messages.get(decision, f"准入决策：{admission.get('label', '未知')}")

    if decision == "accept":
        st.success(title)
    elif decision == "reject":
        st.error(title)
    else:
        st.warning(title)

    st.caption(
        "这是策略建议，不代表已接单、已调度或已预约资源；"
        f"策略版本 `{admission.get('policy_version', '—')}`。"
    )

    reasons = admission.get("reasons") or []
    if reasons:
        st.markdown("**决策依据**")
        for reason in reasons:
            st.markdown(f"- {reason}")

    checks = admission.get("checks") or []
    rows = []
    for check in checks:
        if not isinstance(check, Mapping):
            continue
        rows.append({
            "门禁": check.get("label", ""),
            "状态": STATE_LABELS.get(check.get("state"), check.get("state", "未知")),
            "依据": check.get("detail", ""),
        })
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)

    render_calibration_card(result)


def render_evaluation_issue(result: Mapping, inputs: Any = None, show_raw: bool = True) -> bool:
    """异常、暂缓或拦截分支：只解释原因，不编造绿色收益。"""
    if not isinstance(result, Mapping):
        st.error("未收到有效的业务评估结果。")
        return True

    status = result.get("status")
    admission = result.get("admission", {})
    decision = admission.get("decision") if isinstance(admission, Mapping) else None

    if status in {"ok", "accepted"} and decision != "reject":
        return False

    estimate = result.get("estimate", {}) if isinstance(result.get("estimate"), Mapping) else {}

    if status == "insufficient_data":
        samples = estimate.get("sample_count", 0)
        missing = estimate.get("additional_samples_needed")
        st.markdown("#### 暂缓原因：缺少匹配的耗时证据")
        st.write(
            f"当前配置匹配到 **{samples}** 条成功历史，低于 **{estimate.get('minimum_sample_count', business.MIN_HISTORY_SAMPLES)}** 条门槛"
            + (f"，还差 **{missing}** 条。" if missing else "。")
        )
        st.caption("系统不跨模型、不跨工作量、不跨卡数外推耗时，因此不会给出“能跑/不能跑”的结论。")
    elif status == "resource_insufficient":
        resource = result.get("resource", {}) if isinstance(result.get("resource"), Mapping) else {}
        st.markdown("#### 拦截原因：当前快照可用算力单元不足")
        st.write(
            f"申请 **{result.get('inputs', {}).get('device_count', '—')}** 张，"
            f"当前模拟快照可用 **{resource.get('available_npu', '—')}** 张。"
        )
        st.caption("该结论只针对当前快照；资源释放或调度后需重新评估。")
    elif status == "deadline_infeasible":
        st.markdown("#### 拦截原因：按当前耗时估计无法在截止时间内完成")
        calibration = result.get("calibration", {})
        if isinstance(calibration, Mapping) and calibration.get("applied"):
            st.warning(
                f"系统按同规格实测偏差，把排程耗时由基准 **{calibration.get('raw_p80_minutes')} 分钟** "
                f"校准为 **{calibration.get('calibrated_duration_minutes')} 分钟**；"
                "即使立即启动也会超出截止时间，触发防御性拦截。"
            )
        else:
            st.write(f"当前历史 P80 耗时：**{estimate.get('p80_minutes', '未知')} 分钟**。")
    elif status == "energy_data_invalid":
        green = result.get("green_optimization", {})
        reason = green.get("reason") if isinstance(green, Mapping) else None
        st.markdown("#### 绿色排程不可用：能源时序数据不完整")
        st.markdown(
            f"- **任务准入**：{admission.get('label', '—')}（资源与耗时结论仍然有效）\n"
            f"- **绿色排程**：不生成碳排/电费数字，也不给绿色窗口建议\n"
            f"- **原因**：{reason or '能源分段存在缺口或重叠'}"
        )
    else:
        st.warning(f"任务未被接纳：{result.get('reason') or status or '未知状态'}")

    render_counterfactual_card(result, inputs, key_prefix="issue_cf")

    if show_raw:
        with st.expander("查看原始业务 JSON 凭据"):
            st.json(dict(result))

    return True


# =========================================================================
# 反事实诊断：用真实 dry-run 推演，不编造收益
# =========================================================================

def _outcome_of(simulation: Mapping) -> Dict[str, Any]:
    admission = simulation.get("admission", {})
    decision = admission.get("decision") if isinstance(admission, Mapping) else None
    estimate = simulation.get("estimate", {}) if isinstance(simulation.get("estimate"), Mapping) else {}
    calibration = simulation.get("calibration", {}) if isinstance(simulation.get("calibration"), Mapping) else {}
    recommended = simulation.get("recommended", {}) if isinstance(simulation.get("recommended"), Mapping) else {}

    duration = (
        calibration.get("calibrated_duration_minutes")
        if calibration.get("applied")
        else estimate.get("p80_minutes")
    )

    return {
        "status": simulation.get("status"),
        "decision": decision,
        "label": DECISION_LABELS.get(decision, "未知"),
        "duration_min": duration,
        "carbon_kg": recommended.get("estimated_carbon_kg"),
        "cost_cny": recommended.get("estimated_cost_cny"),
    }


def _simulate_option(base_inputs: Mapping, changes: Dict[str, Any]) -> Optional[Mapping]:
    try:
        return business.simulate_changes(dict(base_inputs), changes)
    except (ValueError, KeyError, TypeError):
        return None


def render_counterfactual_card(
    result: Mapping,
    inputs: Any = None,
    key_prefix: str = "issue_cf",
) -> List[Dict[str, Any]]:
    """渲染反事实卡片（兼容旧调用名）。

    真正的推演与渲染在 diagnose_counterfactual；这里保留一个稳定入口，
    避免异常/拦截分支因为函数名漂移而 NameError。
    """
    return diagnose_counterfactual(result, inputs, key_prefix=key_prefix)


def diagnose_counterfactual(
    result: Mapping,
    inputs: Any = None,
    key_prefix: str = "issue_cf",
) -> List[Dict[str, Any]]:
    """对未通过的任务，计算“改哪个可协商参数才可能通过”，并如实给出重算结果。

    只动截止时间、最大等待与卡数这类可协商资源参数；不会建议改模型或缩小规模去
    凑历史样本，避免把“补证据”偷换成“改需求”。
    """
    if not isinstance(result, Mapping):
        return []

    admission = result.get("admission", {})
    decision = admission.get("decision") if isinstance(admission, Mapping) else None
    if decision == "accept":
        return []

    base_inputs = dict(inputs) if isinstance(inputs, Mapping) else dict(result.get("inputs") or {})
    if not base_inputs:
        return []

    status = result.get("status")
    estimate = result.get("estimate", {}) if isinstance(result.get("estimate"), Mapping) else {}
    calibration = result.get("calibration", {}) if isinstance(result.get("calibration"), Mapping) else {}
    resource = result.get("resource", {}) if isinstance(result.get("resource"), Mapping) else {}

    effective = (
        calibration.get("calibrated_duration_minutes")
        if calibration.get("applied")
        else estimate.get("p80_minutes")
    )
    options: List[Dict[str, Any]] = []

    if status == "deadline_infeasible" and effective:
        # 以 30 分钟为粒度，找“校准耗时 + 30 分钟缓冲”的最小可行截止时间。
        needed_minutes = float(effective) + 30.0
        relaxed_hours = min(48.0, (int(needed_minutes // 30) + 1) * 0.5)
        deadline_changes = {
            "deadline_hours": relaxed_hours,
            "max_wait_hours": max(float(base_inputs.get("max_wait_hours") or 0.0), relaxed_hours / 2),
        }
        sim = _simulate_option(base_inputs, deadline_changes)
        if sim is not None:
            outcome = _outcome_of(sim)
            options.append({
                "id": "relax_deadline",
                "title": f"方案 A：把截止时间放宽到 {relaxed_hours:.1f} 小时",
                "type": "SLA 弹性",
                "icon": "⏱️",
                "changes": deadline_changes,
                "reasoning": (
                    f"当前校准耗时约 **{float(effective):.0f} 分钟**，原截止时间只有 "
                    f"**{float(base_inputs.get('deadline_hours') or 0) * 60:.0f} 分钟**。"
                    f"按 {relaxed_hours:.1f} 小时重算后：决策 **{outcome['label']}**"
                    + (f"，推荐窗口碳排 {outcome['carbon_kg']:.3f} kgCO2" if outcome.get("carbon_kg") is not None else "")
                    + "。"
                ),
                "outcome": outcome,
            })

        current_devices = int(base_inputs.get("device_count") or 0)
        available = int(resource.get("available_npu") or 0)
        doubled = current_devices * 2
        if 0 < doubled <= available:
            sim = _simulate_option(base_inputs, {"device_count": doubled})
            if sim is not None:
                outcome = _outcome_of(sim)
                note = (
                    f"扩容到 {doubled} 张后决策为 **{outcome['label']}**"
                    + (f"，预估耗时 {outcome['duration_min']} 分钟" if outcome.get("duration_min") else "")
                    + "。"
                )
                if outcome.get("decision") != "accept":
                    note += "演示历史库没有该卡数的匹配样本，需先补充基准数据，扩容才会生效。"
                options.append({
                    "id": "scale_out",
                    "title": f"方案 B：扩容到 {doubled} 张算力单元",
                    "type": "算力弹性",
                    "icon": "⚡",
                    "changes": {"device_count": doubled},
                    "reasoning": note,
                    "outcome": outcome,
                })

    elif status == "resource_insufficient":
        available = int(resource.get("available_npu") or 0)
        if available > 0:
            changes = {
                "device_count": available,
                "deadline_hours": float(base_inputs.get("deadline_hours") or 0.0),
            }
            sim = _simulate_option(base_inputs, changes)
            if sim is not None:
                outcome = _outcome_of(sim)
                options.append({
                    "id": "fit_available",
                    "title": f"方案 A：按当前可用 {available} 张重新评估",
                    "type": "规格自适应",
                    "icon": "🧩",
                    "changes": changes,
                    "reasoning": (
                        f"把卡数改为当前快照可用的 **{available} 张**后重算：决策 **{outcome['label']}**。"
                        + (
                            "注意：卡数变化会改变匹配历史，耗时需要重新取证。"
                            if outcome.get("decision") != "accept"
                            else ""
                        )
                    ),
                    "outcome": outcome,
                })

    if not options:
        return []

    st.markdown("### 🪄 反事实诊断：改哪个可协商参数才可能通过")
    st.caption(
        "每个方案都由系统用 **dry-run 评估**真实重算（不落盘、不进偏差统计），"
        "并如实展示重算后的决策；系统不会替你修改模型、规模或卡数去凑历史样本。"
    )

    for idx, opt in enumerate(options):
        outcome = opt.get("outcome") or {}
        st.markdown(f"**{opt['icon']} {opt['title']}** · `{opt['type']}`")
        st.write(opt["reasoning"])

        color = "#059669" if outcome.get("decision") == "accept" else "#b45309"
        st.markdown(
            f"<span style='color:{color};font-weight:600;'>重算结论：{outcome.get('label', '—')}"
            f"（status={outcome.get('status', '—')}）</span>",
            unsafe_allow_html=True,
        )

        btn_key = f"{key_prefix}_apply_{opt['id']}_{idx}"
        if st.button(f"🪄 把这些参数填入评估表单", key=btn_key):
            st.session_state["pending_eval_patch"] = dict(opt["changes"])
            st.session_state["remediation_banner"] = (
                "已把反事实方案参数填入表单，请点击【开始准入评估】查看真实重算结果。"
            )
            st.rerun()

    return options


# =========================================================================
# 收益对比与审计报告
# =========================================================================

def compute_benefit(baseline: Mapping, selected: Mapping) -> Dict[str, Any]:
    base_cost = float(baseline.get("cost_cny") or 0.0)
    sel_cost = float(selected.get("cost_cny") or 0.0)
    base_carbon = float(baseline.get("carbon_kg") or 0.0)
    sel_carbon = float(selected.get("carbon_kg") or 0.0)

    cost_saved = base_cost - sel_cost
    carbon_saved = base_carbon - sel_carbon

    return {
        "cost_saved": cost_saved,
        "cost_saved_pct": (cost_saved / base_cost * 100.0) if base_cost > 0 else 0.0,
        "carbon_saved": carbon_saved,
        "carbon_saved_pct": (carbon_saved / base_carbon * 100.0) if base_carbon > 0 else 0.0,
        "green_delta": (selected.get("green_ratio") or 0.0) - (baseline.get("green_ratio") or 0.0),
    }


def render_cost_and_carbon_summary(
    baseline: Mapping,
    selected: Mapping,
    preference_label: str,
) -> None:
    benefit = compute_benefit(baseline, selected)

    st.markdown(f"### 💡 当前偏好下的估算差异（{preference_label}）")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "估算电费差异",
        f"¥ {benefit['cost_saved']:.3f}",
        delta=f"-{benefit['cost_saved_pct']:.1f}%",
        delta_color="normal",
    )
    col2.metric(
        "估算碳排差异",
        f"{benefit['carbon_saved']:.3f} kgCO2",
        delta=f"-{benefit['carbon_saved_pct']:.1f}%",
        delta_color="normal",
    )
    col3.metric("推荐窗口耗电量", f"{float(selected.get('energy_kwh') or 0.0):.3f} kWh")
    col4.metric(
        "绿电占比（推算）",
        _fmt_ratio(selected.get("green_ratio")),
        delta=f"{benefit['green_delta']:+.1f} 个百分点",
        delta_color="normal",
    )

    st.caption(
        "口径说明：碳排按 `功率 × 分段时长 × 碳强度` 积分，仅计电力 CO2（与官方因子口径一致），"
        "未含 CH4/N2O 等其他温室气体，因此不标 CO2e；电价按典型算力枢纽峰谷规则假设（derived）；"
        "绿电占比由碳强度单调映射推算（derived），不是绿电计量数据。以上均为假设条件下的估算，"
        "不代表已实现实际减排或实际结算。"
    )


def render_plan_table(result: Mapping, selected: Dict[str, Any]) -> None:
    baseline = result.get("baseline") or {}
    recommended = result.get("recommended") or {}

    def row(name: str, plan: Mapping) -> Dict[str, str]:
        return {
            "方案": name,
            "等待": f"{float(plan.get('wait_minutes') or 0.0) / 60.0:.2f} h",
            "开始": _format_datetime(plan.get("start")),
            "完成": _format_datetime(plan.get("finish")),
            "耗电 (kWh)": f"{float(plan.get('estimated_energy_kwh') or 0.0):.3f}",
            "碳排 (kgCO2)": f"{float(plan.get('estimated_carbon_kg') or 0.0):.3f}",
            "电费 (元)": f"{float(plan.get('estimated_cost_cny') or 0.0):.3f}",
            "绿电占比(推算)": _fmt_ratio(plan.get("avg_green_ratio")),
        }

    table = [row("立即启动（基线）", baseline), row("引擎按调度策略推荐", recommended)]
    if selected and selected.get("plan_id") != recommended.get("plan_id"):
        table.append(row("当前页面偏好选择", selected))
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption("表中的开始/完成时间均为北京时间（UTC+8）；评估凭据内部保存 UTC 时间戳。")


def _series_svg(energy_series: List[Dict[str, Any]]) -> str:
    if not energy_series:
        return "30,110 200,90 350,45 500,120 670,130"

    values = [float(item.get("carbon_intensity") or 0.0) for item in energy_series]
    high = max(values) or 1.0
    points = []
    for index, value in enumerate(values):
        x = int(30 + (index / max(len(values) - 1, 1)) * 640)
        y = int(140 - (value / high) * 105)
        points.append(f"{x},{y}")
    return " ".join(points)


def generate_esg_audit_html(
    result: Mapping,
    baseline: Mapping,
    selected: Mapping,
    preference_label: str,
) -> str:
    """生成“内部核算底稿”，不冒充第三方认证，也不写虚构签名。"""
    inputs = result.get("inputs") or {}
    estimate = result.get("estimate") or {}
    calibration = result.get("calibration") or {}
    admission = result.get("admission") or {}
    benefit = compute_benefit(baseline, selected)

    payload = json.dumps(dict(result), ensure_ascii=False, sort_keys=True, default=str)
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    eval_id = result.get("evaluation_id") or "未落盘（dry-run）"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    decision = DECISION_LABELS.get(admission.get("decision"), "—")
    basis = estimate.get("basis", "—")

    def num(value, digits=3):
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "—"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>算力任务能效与碳排核算底稿 - {eval_id}</title>
<style>
  @page {{ size: A4; margin: 15mm; }}
  body {{ font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; color: #1e293b; margin: 0; padding: 28px; background: #f8fafc; }}
  .wrap {{ max-width: 860px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 36px; }}
  h1 {{ font-size: 21px; margin: 0 0 6px; }}
  .sub {{ color: #64748b; font-size: 12px; }}
  .notice {{ margin: 16px 0; padding: 12px 14px; background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; font-size: 12px; color: #92400e; }}
  .meta {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px 18px; background: #f8fafc; border-radius: 8px; padding: 14px; margin: 16px 0; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin: 8px 0 18px; }}
  th {{ background: #f1f5f9; text-align: left; padding: 8px; border-bottom: 1px solid #cbd5e1; }}
  td {{ padding: 8px; border-bottom: 1px solid #e2e8f0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 14px 0; }}
  .kpi {{ border: 1px solid #e2e8f0; border-top: 3px solid #10b981; border-radius: 8px; padding: 12px; }}
  .kpi b {{ display: block; font-size: 18px; }}
  .kpi span {{ font-size: 11px; color: #64748b; }}
  .foot {{ border-top: 1px solid #e2e8f0; margin-top: 22px; padding-top: 12px; font-size: 11px; color: #64748b; }}
  code {{ word-break: break-all; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>算力任务能效与碳排核算底稿</h1>
  <div class="sub">绿算智策 · AscendGreen｜动态偏好：{preference_label}</div>

  <div class="notice">
    本底稿由系统自动生成，用于项目内部复盘与演示。<b>它不是第三方认证报告</b>，
    资源、耗时历史与碳强度曲线均为模拟数据，电价与绿电占比为推算值；
    所载数值是假设条件下的估算，不构成减排声明、结算凭证或 SLA 承诺。
  </div>

  <div class="meta">
    <div><b>评估单号：</b> {eval_id}</div>
    <div><b>生成时间：</b> {generated_at}</div>
    <div><b>任务 / 模型：</b> {inputs.get('task_type', '—')} / {inputs.get('model_name', '—')}</div>
    <div><b>规模 / 卡数：</b> {inputs.get('workload_size', '—')} items / {inputs.get('device_count', '—')} 张</div>
    <div><b>截止 / 最大等待：</b> {inputs.get('deadline_hours', '—')} h / {inputs.get('max_wait_hours', '—')} h</div>
    <div><b>功率假设：</b> {inputs.get('power_kw', '—')} kW（任务总平均）</div>
    <div><b>接入决策：</b> {decision}</div>
    <div><b>耗时基准：</b> {basis}（样本 {estimate.get('sample_count', '—')} 条）</div>
    <div><b>闭环校准：</b> {'已生效，系数 ' + str(calibration.get('factor')) if calibration.get('applied') else '未生效'}</div>
    <div><b>数据版本：</b> {result.get('data_version', '—')}</div>
  </div>

  <div class="kpis">
    <div class="kpi"><span>估算电费差异</span><b>¥ {benefit['cost_saved']:.3f}</b><span>{benefit['cost_saved_pct']:.1f}%</span></div>
    <div class="kpi"><span>估算碳排差异</span><b>{benefit['carbon_saved']:.3f} kg</b><span>{benefit['carbon_saved_pct']:.1f}%</span></div>
    <div class="kpi"><span>推荐窗口耗电</span><b>{num(selected.get('energy_kwh'))} kWh</b><span>绿电占比(推算) {_fmt_ratio(selected.get('green_ratio'))}</span></div>
  </div>

  <h3>调度窗口对比</h3>
  <table>
    <thead><tr><th>方案</th><th>等待</th><th>开始</th><th>完成</th><th>耗电 (kWh)</th><th>碳排 (kgCO2)</th><th>电费 (元)</th></tr></thead>
    <tbody>
      <tr>
        <td>立即启动（基线）</td>
        <td>0.00 h</td>
        <td>{_format_datetime(baseline.get('start'))}</td>
        <td>{_format_datetime(baseline.get('finish'))}</td>
        <td>{num(baseline.get('energy_kwh'))}</td>
        <td>{num(baseline.get('carbon_kg'))}</td>
        <td>{num(baseline.get('cost_cny'))}</td>
      </tr>
      <tr style="background:#f0fdf4;">
        <td><b>当前选中方案（{preference_label}）</b></td>
        <td>{float(selected.get('wait_hours') or 0.0):.2f} h</td>
        <td>{_format_datetime(selected.get('start'))}</td>
        <td>{_format_datetime(selected.get('finish'))}</td>
        <td>{num(selected.get('energy_kwh'))}</td>
        <td>{num(selected.get('carbon_kg'))}</td>
        <td>{num(selected.get('cost_cny'))}</td>
      </tr>
    </tbody>
  </table>

  <h3>碳强度曲线（模拟）</h3>
  <svg viewBox="0 0 700 160" width="100%" height="160" xmlns="http://www.w3.org/2000/svg">
    <line x1="30" y1="30" x2="670" y2="30" stroke="#e2e8f0" stroke-dasharray="4" />
    <line x1="30" y1="85" x2="670" y2="85" stroke="#e2e8f0" stroke-dasharray="4" />
    <line x1="30" y1="140" x2="670" y2="140" stroke="#cbd5e1" stroke-width="1.5" />
    <polyline fill="none" stroke="#10b981" stroke-width="3" points="{_series_svg(result.get('energy_series') or [])}" />
    <text x="35" y="24" font-size="10" fill="#64748b">碳强度高位</text>
    <text x="35" y="132" font-size="10" fill="#059669">低碳窗口</text>
  </svg>

  <div class="foot">
    <div>内容指纹（对本次评估 JSON 计算 SHA-256，用于比对内容是否被改动）：<code>{fingerprint}</code></div>
    <div>生成器：绿算智策 · AscendGreen ｜ schema {result.get('schema_version', '—')} ｜ 策略 {result.get('strategy_version', '—')}</div>
  </div>
</div>
</body>
</html>"""
    return html


def render_raw_json(result: Mapping) -> None:
    with st.expander("🔍 查看完整业务评估 JSON 证据凭据", expanded=False):
        st.json(dict(result))


# =========================================================================
# 一站式渲染主入口
# =========================================================================

def render_evaluation(
    result: Dict[str, Any],
    inputs: Any = None,
    key_prefix: str = "main",
    show_raw: bool = True,
    **kwargs: Any,
) -> None:
    if not isinstance(result, Mapping):
        st.error("未收到可识别的业务评估结果。")
        return

    render_evaluation_context(result)

    if render_evaluation_issue(result, inputs=inputs, show_raw=show_raw):
        return

    render_admission(result)
    st.divider()

    candidates = mark_pareto(build_candidates(result))
    if not candidates:
        st.warning("接入评估已通过，但本轮没有可展示的碳排/电费候选（绿色优化未生成）。")
        if show_raw:
            render_raw_json(result)
        return

    baseline = candidates[0]
    engine_recommended = next(
        (c for c in candidates if c.get("is_engine_recommended")),
        candidates[0],
    )

    default_pref = _strategy_to_preference(result.get("strategy_applied"))
    st.markdown("### 🎛️ 候选窗口偏好切换（只重排，不改准入结论）")
    preference = st.radio(
        "选择关注目标：",
        options=list(PREFERENCE_LABELS.keys()),
        index=list(PREFERENCE_LABELS.keys()).index(default_pref),
        format_func=lambda key: PREFERENCE_LABELS[key],
        horizontal=True,
        key=f"{key_prefix}_pref_radio",
    )
    selected = select_best_candidate_by_preference(candidates, preference)
    preference_label = PREFERENCE_LABELS[preference].split(" (")[0]

    if engine_recommended.get("plan_id") != selected.get("plan_id"):
        st.caption(
            f"引擎按本次调度策略【{result.get('strategy_applied')}】推荐的是 "
            f"{engine_recommended['tag']}（碳排 {engine_recommended['carbon_kg']:.3f} kg）；"
            f"当前页面偏好只用于对比，不改变引擎推荐与准入结论。"
        )

    render_cost_and_carbon_summary(baseline, selected, preference_label)
    render_pareto_frontier_chart(candidates, selected, baseline)

    st.markdown("#### 📋 候选方案明细")
    render_plan_table(result, selected)

    render_energy_dual_axis_chart(result.get("energy_series") or [])

    st.markdown("#### 📄 核算底稿导出（内部复盘用，非认证报告）")
    col1, col2 = st.columns([2, 3])
    with col1:
        report_html = generate_esg_audit_html(result, baseline, selected, preference_label)
        st.download_button(
            "📥 导出核算底稿 (HTML，可另存 PDF)",
            data=report_html,
            file_name=f"green_compute_audit_{result.get('evaluation_id', 'dry_run')}.html",
            mime="text/html",
            width="stretch",
        )
    with col2:
        st.caption(
            "底稿中的每个数字都来自本次评估 JSON；内容指纹可用来核对文件是否被改动。"
            "点击下载后在浏览器打开，按 Ctrl+P 可另存为 PDF。"
        )

    assumptions = result.get("assumptions") or {}
    if assumptions:
        st.caption(
            "假设与边界：仅计运行期能耗（不含等待期与 PUE 附加）；功率取用户给定总平均且假设恒定；"
            "未来资源未核实；候选为 30 分钟网格离散枚举，不保证全局最优。"
        )

    if show_raw:
        render_raw_json(result)
