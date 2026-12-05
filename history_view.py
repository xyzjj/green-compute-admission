import logging
from typing import Any, Dict, List

import streamlit as st

from business import (
    DEMO_HISTORY,
    MIN_HISTORY_SAMPLES,
    MIN_CALIBRATION_SAMPLES,
    get_model_deviation_analytics,
    submit_execution_feedback,
)
from history_store import (
    get_calibration_stats,
    history_summary,
    import_history_csv,
    seed_demo_history,
    template_csv,
)

logger = logging.getLogger(__name__)


def render_feedback_and_deviation_tab(key_prefix: str = "default") -> None:
    """实测反馈录入与偏差看板：全部取自闭环库，写入失败如实报错。"""
    st.subheader("🔄 实测反馈录入与偏差看板")
    st.caption(
        "回填实际运行耗时后，系统按“原始 P80”计算偏差、判定 SLA，并把成功样本回写基准库。"
        "同一评估单只登记一次，重复提交不会重复计入统计。"
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 📝 录入单次任务实测数据")
        with st.form(f"feedback_form_{key_prefix}"):
            eval_id = st.text_input(
                "关联评估单号（如 eval-xxxx）",
                value="",
                help="填写后自动带出任务类型、模型、卡数、工作量、原始 P80、截止时间与推荐启动窗口。",
                key=f"{key_prefix}_eval_id",
            )
            actual_min = st.number_input(
                "实际运行耗时（分钟）",
                min_value=1.0,
                max_value=2880.0,
                value=105.0,
                step=1.0,
                key=f"{key_prefix}_actual_min",
            )
            actual_start = st.text_input(
                "实际启动时刻（可选，ISO 格式）",
                value="",
                help="留空时按推荐窗口启动判定 SLA；填了则按实际启动时刻计算完成时间。",
                key=f"{key_prefix}_actual_start",
            )
            status = st.selectbox(
                "执行结果",
                options=["success", "failed", "timeout"],
                key=f"{key_prefix}_status",
            )
            submit_fb = st.form_submit_button("提交反馈至闭环库", type="primary")

        if submit_fb:
            try:
                if not eval_id.strip():
                    raise ValueError("请填写评估单号：它用于关联原始 P80、截止时间与推荐启动窗口。")

                res = submit_execution_feedback(
                    evaluation_id=eval_id.strip(),
                    actual_duration_min=float(actual_min),
                    actual_start=actual_start.strip() or None,
                    status=status,
                )

                if res.get("duplicate"):
                    st.warning(
                        f"该评估单已登记过反馈（feedback_id={res.get('feedback_id')}），"
                        "本次未重复计入偏差统计。"
                    )
                else:
                    dev = res.get("duration_deviation_pct")
                    dev_text = f"{dev:+.1f}%" if dev is not None else "无基准耗时，未计算"
                    st.success(f"✅ 反馈已写入闭环库（凭据 {res.get('feedback_id')}），偏差 {dev_text}")

                col_a, col_b = st.columns(2)
                col_a.write(
                    f"• **SLA**：{'⚠️ 违约' if res.get('deadline_missed') else '✅ 达标 / 未判定'}"
                    f"（依据：{res.get('sla_basis') or '未知'}）"
                )
                col_b.write(
                    "• **基准库**："
                    + ("已回写实测样本" if res.get("benchmark_written") else "未回写（缺工作量或已存在）")
                )
                if not res.get("benchmark_written") and status == "success":
                    st.caption(
                        "未回写通常有两个原因：评估单缺工作量字段，或同一记录已存在。"
                        "基准库只在成功执行且工作量明确时才更新，避免污染分位数。"
                    )
            except Exception as exc:
                st.error(f"反馈写入失败：{exc}")
                st.caption("请确认单号存在于 records/evaluations，且该评估记录包含完整的任务参数。")

    with col2:
        st.markdown("#### 📊 闭环偏差与 SLA 看板")
        try:
            analytics = get_model_deviation_analytics()
        except Exception as exc:
            st.error(f"偏差统计读取失败：{exc}")
            analytics = []

        if analytics:
            rows = [
                {
                    "任务类型": item.get("task_type"),
                    "模型": item.get("model_name"),
                    "卡数": item.get("device_count"),
                    "规模": item.get("workload_size") or "未记录",
                    "样本": item.get("sample_count"),
                    "平均偏差": f"{item.get('avg_deviation_pct', 0):+.1f}%",
                    "最大偏差": f"{item.get('max_deviation_pct', 0):+.1f}%",
                    "SLA 违约": item.get("deadline_miss_count"),
                }
                for item in analytics
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
            st.caption("偏差 =（实测 − 原始 P80）/ 原始 P80；样本来自用户回填，系统未核验真实性。")
        else:
            st.info("闭环库暂无可用反馈样本。提交一次带评估单号的反馈后，这里会显示真实统计。")

        calibratable = [
            item for item in analytics
            if int(item.get("sample_count") or 0) >= MIN_CALIBRATION_SAMPLES
            and float(item.get("avg_deviation_pct") or 0) > 0
        ]
        if calibratable:
            st.success(
                "已达到校准门槛（≥5 条且平均正偏差）的配置："
                + "、".join(
                    f"{item['model_name']}/{item['device_count']}卡"
                    for item in calibratable
                )
                + "。下一次同规格评估会自动上浮安全裕量（系数上限 1.35）。"
            )
        else:
            st.caption(
                f"校准门槛：同一任务类型 + 模型 + 卡数 + 工作量累计 {MIN_CALIBRATION_SAMPLES} 条成功反馈，"
                "且平均偏差为正，才会参与下一次评估；系数上限 1.35。"
            )


def _render_benchmark_samples_tab() -> None:
    """历史基准样本管理与覆盖情况子视图。"""
    st.warning(
        "当前接入评估使用模拟资源快照。耗时基准优先采用达到 10 条门槛的 measured 成功样本，"
        "不足时回退到 synthetic 演示样本；资源仍然来自模拟快照，不代表真实集群。"
        "数据来源由上传者声明，系统尚未验证其真实性。"
    )

    try:
        seed_demo_history(DEMO_HISTORY, namespace="builtin-demo-v1")
    except Exception:
        logger.exception("History initialization failed")
        st.error("历史数据库初始化失败，请检查终端日志和目录权限。")
        return

    with st.expander("🧪 演示数据：阶梯 / 扩展基准（多任务、多卡数）"):
        st.caption(
            "内置基准只覆盖 8 卡场景。阶梯基准补 4/16 卡；扩展基准补 46 种"
            "「任务类型 × 模型 × 规模 × 卡数」组合（690 条）。"
            "全部为 synthetic，使用独立命名空间，不会覆盖已有样本，也不会被统计成实测。"
        )
        if st.button("注入阶梯基准（demo_model 4 卡 / deepseek 8 卡 / qwen 16 卡）", key="seed_ladder_btn"):
            try:
                from seed_benchmark_data import seed_ladder_benchmark

                seed_ladder_benchmark()
                st.success("阶梯基准已注入（重复执行不会重复写入）。")
                st.rerun()
            except Exception:
                logger.exception("Ladder seed failed")
                st.error("阶梯基准注入失败，请检查终端日志。")

        if st.button("注入扩展基准（46 种组合 / 690 条 synthetic）", key="seed_catalog_btn"):
            try:
                from seed_benchmark_data import seed_catalog_benchmark

                result = seed_catalog_benchmark()
                st.success(
                    f"扩展基准已注入 {result['rows']} 条（重复执行不会重复写入）。"
                    "注意：这些是合成样本，不是真机实测。"
                )
                st.rerun()
            except Exception:
                logger.exception("Catalog seed failed")
                st.error("扩展基准注入失败，请检查终端日志。")

    st.markdown("### 1. 下载模板")
    st.download_button(
        "下载历史 CSV 模板",
        data=template_csv(),
        file_name="history_template.csv",
        mime="text/csv",
        key="download_history_template",
    )
    st.caption(
        "模板中的记录仅用于说明格式。导入前请替换为你自己的记录，"
        "不要通过复制同一次运行来凑够样本数。"
    )

    st.markdown("### 2. 导入历史")
    uploaded = st.file_uploader(
        "选择 UTF-8 CSV 文件",
        type=["csv"],
        key="history_csv_upload",
    )
    confirmed = st.checkbox(
        "我已核对数据来源、运行状态与记录编号；"
        "不同编号应对应不同运行或明确标注的模拟样本。",
        key="history_import_confirmed",
    )

    if st.button("校验并导入", type="primary", key="import_history_button"):
        if uploaded is None:
            st.warning("请先选择 CSV 文件。")
        elif not confirmed:
            st.warning("请先确认数据来源和记录编号。")
        else:
            try:
                result = import_history_csv(uploaded.getvalue())
            except ValueError as error:
                st.error(str(error))
            except Exception:
                logger.exception("History import failed")
                st.error("历史导入失败，请检查终端日志。不要在反馈中公开敏感任务数据。")
            else:
                st.success(
                    f'导入完成：新增 {result["inserted"]} 条，'
                    f'跳过相同记录 {result["skipped"]} 条。'
                )
                st.caption(f'文件 SHA-256：{result["file_sha256"]}')

    st.markdown("### 3. 配置覆盖情况")
    try:
        summaries = history_summary()
    except Exception:
        logger.exception("History summary failed")
        st.error("读取历史统计失败，请检查终端日志。")
        return

    rows: List[Dict[str, Any]] = []
    for item in summaries:
        success = int(item["success_count"] or 0)
        missing = max(0, MIN_HISTORY_SAMPLES - success)

        if item["data_source"] == "measured":
            coverage = (
                "达到门槛，将接管耗时基准"
                if missing == 0
                else f"实测样本不足，还需 {missing} 条；当前仍用 synthetic 基准"
            )
        elif item["data_source"] == "synthetic":
            coverage = (
                "达到样本门槛，可参与评估"
                if missing == 0
                else f"成功样本不足，还需至少 {missing} 条"
            )
        else:
            coverage = "仅存储，不用于当前评估"

        rows.append({
            "任务类型": item["task_type"],
            "模型": item["model_name"],
            "工作量": item["workload_size"],
            "设备类型": item["device_type"],
            "卡数": item["device_count"],
            "来源": item["data_source"],
            "成功": success,
            "失败": item["failed_count"],
            "取消": item["cancelled_count"],
            "覆盖情况": coverage,
        })

    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info("当前没有历史数据。")

    st.info(
        "达到样本数量门槛不等于建议接入：还需通过资源与截止时间门禁。"
        "导入完成后请返回“任务准入评估”重新提交；已有评估结果不会自动改变。"
    )

    with st.expander("当前版本边界"):
        st.markdown(
            """
- 不自动执行任务，不采集真实设备运行结果；
- 不验证上传者声明的 measured 来源是否真实；
- 失败和取消记录保留统计，但不参与成功耗时分位数；
- 成功耗时分位数不能替代失败风险分析；
- 匹配条件为任务类型 + 模型 + 工作量 + 卡数 + 设备类型，尚未细分软件环境与模型版本；
- 证据指纹用于识别内容变化，不等于防篡改审计。
            """
        )


def render_history_center() -> None:
    """历史数据中心统一主入口（双 Tab 结构）。"""
    st.subheader("历史数据中心")
    st.caption("管理事前评估基准样本与证据链，追踪事后执行偏差与 SLA 履约闭环。")

    tab_samples, tab_feedbacks = st.tabs([
        "📚 历史基准样本管理",
        "🎯 执行反馈与偏差监控",
    ])

    with tab_samples:
        _render_benchmark_samples_tab()

    with tab_feedbacks:
        render_feedback_and_deviation_tab()
