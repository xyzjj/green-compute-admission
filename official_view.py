"""公开数据核验页：来源、完整性、回放结果与使用边界。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import business
from providers import official
from providers.backtest import controlled_slowdown_backtest


@st.cache_data(show_spinner=False)
def _catalog():
    return official.dataset_catalog(), official.verify_manifest()


@st.cache_data(show_spinner=False)
def _gb_replay():
    return official.gb_replay()


@st.cache_data(show_spinner=False)
def _eagle_summary():
    return official.eagle_summary()


@st.cache_data(show_spinner=False)
def _eagle_backtest():
    return official.eagle_backtest()


@st.cache_data(show_spinner=False)
def _gb_segments():
    return official.gb_carbon_segments()


@st.cache_data(show_spinner=False)
def _qinghai_check():
    return official.qinghai_profile_check(business.CARBON_PROFILE_MEAN)


@st.cache_data(show_spinner=False)
def _evolution_backtest():
    return controlled_slowdown_backtest()


def _render_catalog() -> None:
    catalog, verified = _catalog()
    st.markdown("### 1. 数据来源与完整性")
    st.caption(
        "所有数据来自公开机构；已导出为 CSV 并记录 SHA-256。"
        "哈希核对结果见下方，文件被改动会直接暴露。"
    )

    rows = []
    for item in catalog:
        rows.append({
            "数据集": item["title"],
            "发布机构": item["publisher"],
            "条数": item["rows"],
            "可信度": item["trust"],
            "时区": item["timezone"],
        })
    st.dataframe(rows, width="stretch", hide_index=True)

    links = " ｜ ".join(
        f"[{item['dataset']}]({item['url']})" for item in catalog if item.get("url")
    )
    st.markdown(f"**原始来源：** {links}")

    if all(verified.values()):
        st.success(f"✅ 4 个 CSV 的 SHA-256 与 manifest 一致（{', '.join(verified)}）。")
    else:
        bad = [key for key, ok in verified.items() if not ok]
        st.error(f"❌ 以下文件哈希不一致，请重新导出：{bad}")

    st.caption(
        "许可与引用条款以原始站点为准；本页只做方法验证，不宣称同一昇腾机房的生产闭环。"
    )


def _render_gb() -> None:
    replay = _gb_replay()
    segments = _gb_segments()

    st.markdown("### 2. GB 碳时序回放：预测误差会吃掉多少移峰收益")
    st.caption(
        "数据：英国电网 2023-01-01 的 96 段半小时数据（published）。"
        "用决策时点可得的 forecast 选窗口，再用实际值结算；只统计事后确实存在移峰空间的决策点。"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("有效决策点", replay["n_points"])
    col2.metric(
        "平均捕获率",
        f"{replay['mean_capture'] * 100:.1f}%",
        help="实际拿到的节碳量 / 事后最优节碳量",
    )
    col3.metric("中位捕获率", f"{replay['median_capture'] * 100:.1f}%")
    col4.metric("预测 MAE", f"{replay['mae_g']:.2f} g/kWh")

    st.markdown(
        f"- 平均来看：预测排程节碳 **{replay['mean_planned_saving_pct']:.2f}%**，"
        f"事后最优可节碳 **{replay['mean_hindsight_saving_pct']:.2f}%**；"
        f"**{replay['share_capture_gt50'] * 100:.1f}%** 的决策点能拿到一半以上收益，"
        f"**{replay['share_non_positive'] * 100:.1f}%** 的决策点反而不如立即启动。"
    )
    st.caption(
        f"示例（中位点）：决策时刻 {replay['example']['decision_time'][:16]}，"
        f"预测选择 {replay['example']['planned_start'][:16]} 启动；"
        f"立即启动 {replay['example']['immediate_kg_per_kwh']:.4f} → "
        f"实际 {replay['example']['planned_kg_per_kwh']:.4f} kgCO2/kWh"
        f"（事后最优 {replay['example']['hindsight_kg_per_kwh']:.4f}）。"
    )

    df = pd.DataFrame([
        {"时间": item["start"], "actual": item["actual_g"], "forecast": item["forecast_g"]}
        for item in segments
    ])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["时间"], y=df["actual"], name="actual（事后估计）",
                             line=dict(color="#059669", width=2.5)))
    fig.add_trace(go.Scatter(x=df["时间"], y=df["forecast"], name="forecast（决策时可用）",
                             line=dict(color="#f59e0b", width=2, dash="dot")))
    fig.update_layout(
        title="GB 48 小时碳强度：预测 vs 实际（gCO2/kWh）",
        xaxis_title="UTC 时间",
        yaxis_title="gCO2/kWh",
        height=340,
        margin=dict(l=40, r=30, t=50, b=40),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "这张图能回答一个评委常问的问题：你们的绿色排程在预测不完美时还有多少价值。"
        "答案不是 100%，而是平均约七成——这比只报一个漂亮数字更可信。"
    )


def _render_eagle() -> None:
    summary = _eagle_summary()
    backtest = _eagle_backtest()

    st.markdown("### 3. Eagle 真实作业：P80 是否可信、安全裕量该设多大")
    st.caption(
        "数据：NREL Eagle 2023-01-01 提交的 7,643 条 HPC 作业（published）。"
        "只取 COMPLETED 且运行时长大于 0 的作业；按分区 × 申请 GPU 数分组，按时间 7:3 切分。"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("作业数", f"{summary['jobs']:,}")
    col2.metric("申请 GPU 的作业", summary["gpu_jobs"])
    col3.metric("耗时 P50 / P80", f"{summary['duration_p50']:.1f} / {summary['duration_p80']:.1f} 分钟")
    col4.metric("等待 P50 / P80", f"{summary['wait_p50']:.1f} / {summary['wait_p80']:.1f} 分钟")

    st.markdown(
        f"在 **{backtest['n_test']:,}** 条留出作业上，P80 的实际覆盖率是 "
        f"**{backtest['coverage_before'] * 100:.1f}%**（名义 80%），"
        f"MAE 为 **{backtest['mae_before']:.1f} 分钟**。"
        "这说明“最近秩 P80”不是拍脑袋，而是能在真实作业分布上兑现的分位数。"
    )

    groups = pd.DataFrame([
        {
            "分区": row["partition"],
            "申请GPU": row["gpus_req"],
            "样本": row["n"],
            "训练/测试": f"{row['n_train']}/{row['n_test']}",
            "P80(训练)": row["p80_train"],
            "测试平均偏差": f"{row['avg_deviation_pct']:+.1f}%",
            "覆盖率(前→后)": f"{row['coverage_before'] * 100:.1f}% → {row['coverage_after'] * 100:.1f}%",
            "是否校准": "是" if row["calibration_applied"] else "否（平均偏差为负，护栏拒绝下调）",
        }
        for row in backtest["groups"]
    ])
    st.dataframe(groups, width="stretch", hide_index=True)

    sweep = pd.DataFrame(backtest["factor_sweep"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sweep["factor"], y=sweep["coverage"] * 100,
                             name="P80 覆盖率 (%)", mode="lines+markers",
                             line=dict(color="#2563eb", width=2.5)))
    fig.add_trace(go.Scatter(x=sweep["factor"], y=sweep["mae"],
                             name="MAE（分钟）", mode="lines+markers", yaxis="y2",
                             line=dict(color="#dc2626", width=2, dash="dot")))
    fig.add_vline(x=1.35, line_dash="dash", line_color="#059669",
                  annotation_text="项目上限 1.35")
    fig.update_layout(
        title="安全裕量系数 vs 覆盖率 / 误差（留出作业）",
        xaxis_title="安全裕量系数",
        yaxis=dict(title="P80 覆盖率 (%)"),
        yaxis2=dict(title="MAE（分钟）", overlaying="y", side="right"),
        height=340,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "1.35 上限的依据：覆盖率从 78.2% 提到 91.1%，MAE 从 54.4 增到 75.4 分钟；"
        "再放宽到 1.5 只多 2.7 个百分点，却多付 10.8 分钟误差。"
        "这不是“越保守越好”，而是一个有数据支撑的折中。"
    )

    st.info(
        "边界：这是 HPC 作业，不是 LLM 推理；GPU 申请数不等于实际使用卡数；"
        "原始时间未标注时区。它验证的是“分位数估计与安全裕量方法”，"
        "不能替代昇腾 910B 上的模型实测。"
    )


def _render_qinghai() -> None:
    check = _qinghai_check()
    spec = official.spec_power_summary()

    st.markdown("### 4. 青海官方因子校准与 PUE 敏感性")
    st.caption(
        "这条数据解决的是“量级”问题：日内形状可以假设，但年均值必须和官方口径对得上。"
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("青海 2023 官方因子", f"{check['official_factor']:.4f} kgCO2/kWh")
    col2.metric("演示曲线年均值", f"{check['profile_mean']:.4f} kgCO2/kWh")
    col3.metric("比值", f"{check['ratio']:.3f}", delta="已对齐" if check["within_5pct"] else "偏离 >5%")

    st.markdown(
        f"因子来源：{check['source']}（{check['year']} 年，published）。"
        f"校准前，演示曲线年均值是 **0.4638**，是青海官方值的 **2.58 倍**；"
        "现在保留日内形状，把年均值缩放到 0.1796，绝对碳排不再与青海口径冲突。"
    )

    years = [row for row in official.qinghai_rows()
             if row["region"] == "青海省" and "电力平均二氧化碳排放因子" in row["indicator"]]
    df = pd.DataFrame([
        {"年份": row["year"], "因子 (kgCO2/kWh)": row["value"], "来源": row["source_id"]}
        for row in sorted(years, key=lambda item: item["year"])
    ])
    st.dataframe(df, width="stretch", hide_index=True)

    energy = 2.733333
    carbon = 0.70278
    pue = official.pue_sensitivity(energy, carbon, 2.203333, pue=1.15)
    st.markdown(
        f"**PUE 敏感性（公开披露的约 1.15，不是本任务实测）**："
        f"演示任务 IT 能耗 {energy:.2f} kWh、碳排 {carbon:.3f} kg，"
        f"按 PUE=1.15 折算为设施侧 {pue['energy_kwh']:.2f} kWh、{pue['carbon_kg']:.3f} kg。"
        "当前主链路仍按 IT 能耗计，不含 PUE；这条只作为敏感性参考，避免把“IT 能耗”说成“总能耗”。"
    )
    st.caption(
        f"SPEC 功率参考：单节点 CPU 服务器空闲 {spec['idle_kw']:.3f} kW、满负载 {spec['full_kw']:.3f} kW，"
        f"相差 {spec['ratio']:.2f} 倍。它不是昇腾 910B；只说明“恒定功率”是一个需要声明的简化。"
    )


def _render_evolution() -> None:
    data = _evolution_backtest()
    moderate = data["moderate"]
    severe = data["severe"]

    st.markdown("### 5. 进化效果回测：反馈积累是否真的让预测更准")
    st.caption(
        "受控漂移场景：真实耗时比基准 P80 慢约 16%，用来检验“5 条门槛 → 偏差上浮 → 预测收敛”"
        "是否按设计工作。**这是合成回测，不是真机**；真实 Eagle 稳态作业为负偏差，护栏不动作。"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("校准后预测", f"{moderate['final_prediction']:.1f} 分钟")
    col2.metric(
        "留出集 MAE",
        f"{moderate['mae_before']:.1f} → {moderate['mae_after']:.1f} 分钟",
    )
    col3.metric(
        "准入决策错误率",
        f"{moderate['decision_error_before'] * 100:.0f}% → "
        f"{moderate['decision_error_after'] * 100:.0f}%",
    )
    col4.metric(
        "严重漂移残留 MAE",
        f"{severe['mae_after']:.1f} 分钟",
        help="漂移 +59% 时系数被 1.35 截断，这是上限的代价",
    )

    image_path = Path(__file__).resolve().parent / "docs" / "assets" / "evolution_backtest.png"
    if image_path.is_file():
        st.image(str(image_path), width="stretch")
    else:
        st.warning(f"回测图缺失：{image_path}")

    st.markdown(
        f"- 前 {data['min_feedback']} 条反馈不动作：预测保持基准 82 分钟，MAE "
        f"{moderate['mae_before']:.1f} 分钟，94% 的放行会超期；\n"
        f"- 第 {data['min_feedback']} 条起按平均正偏差上浮，预测收敛到 "
        f"{moderate['final_prediction']:.1f} 分钟，MAE 降到 {moderate['mae_after']:.1f} 分钟，"
        f"准入决策错误率降到 {moderate['decision_error_after'] * 100:.0f}%；\n"
        f"- 漂移过大（+59%）时系数被 {data['max_factor']:.2f} 截断，MAE 仍有 "
        f"{severe['mae_after']:.1f} 分钟——护栏防止过度外推，但也限制了极端漂移下的精度；\n"
        "- 真实 Eagle 作业的平均偏差为负，按“只对正偏差上浮”的规则护栏不动作，"
        "其 P80 覆盖率保持 78.2%，说明它不会为了“看起来更准”而乱调。"
    )
    st.caption(
        "答辩口径：这张图证明机制在受控漂移下按设计生效；它不是现场实测，"
        "真实闭环仍需昇腾真机任务与功率采样。"
    )


def _render_boundaries() -> None:
    st.markdown("### 6. 这些数据用在哪、没用在哪些地方")
    table = pd.DataFrame([
        {"数据": "青海年度因子", "用在哪": "校准碳曲线年均值、年度碳核算", "没解决什么": "小时级低碳窗口、机房实测"},
        {"数据": "GB 半小时碳时序", "用在哪": "预测/实际回放、覆盖检查、方法验证", "没解决什么": "青海本地碳强度、未来预测"},
        {"数据": "Eagle 作业", "用在哪": "P80 覆盖率、等待分布、安全裕量折中", "没解决什么": "LLM 推理、昇腾性能、实际卡数"},
        {"数据": "SPEC 功率", "用在哪": "功率随负载变化的敏感性说明", "没解决什么": "910B 单卡/节点功率、逐秒曲线"},
        {"数据": "青海 PUE", "用在哪": "设施侧能耗敏感性", "没解决什么": "任务期 PUE、机房实测"},
    ])
    st.dataframe(table, width="stretch", hide_index=True)

    st.warning(
        "答辩时请主动说明：这些公开数据不是同一昇腾机房的生产数据，"
        "因此我们只宣称“方法在公开数据上可复核”，不宣称“已实现物理减排”。"
    )


def render_official_data_tab() -> None:
    st.subheader("公开数据核验")
    st.caption(
        "用公开发布的数据验证三件事：碳曲线量级是否可信、预测排程值多少、P80 与安全裕量是否有依据。"
    )

    try:
        _render_catalog()
        st.divider()
        _render_gb()
        st.divider()
        _render_eagle()
        st.divider()
        _render_qinghai()
        st.divider()
        _render_evolution()
        st.divider()
        _render_boundaries()
    except FileNotFoundError as error:
        st.error(f"公开数据文件缺失：{error}")
    except Exception as error:  # 数据异常时不要让整页崩掉
        st.error(f"公开数据核验失败：{error}")
