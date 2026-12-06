import json
import os
from collections.abc import Mapping

import streamlit as st

from business import evaluate_task
from history_store import get_calibration_stats
from history_view import render_history_center
from official_view import render_official_data_tab
from asset_view import render_asset_tab

# ============================================================
# 页面全局配置
# ============================================================
st.set_page_config(
    page_title="绿算智策 · AscendGreen",
    page_icon="🌱",
    layout="wide",
)

# 云端部署（Streamlit Cloud / Hugging Face）通常用 Secrets 而不是 .env。
# 这里把 Secrets 注入环境变量，agent_service 仍然只读环境变量，代码不用改。
try:
    for _secret_key in ("LLM_API_BASE", "LLM_API_KEY", "LLM_MODEL_ID"):
        if _secret_key not in os.environ and _secret_key in st.secrets:
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:
    # 本地没有 secrets.toml 时忽略；.env 仍可正常使用
    pass

st.title("🌱 绿算智策 · AscendGreen")
st.caption(
    "V0.5｜基于华为 ModelEngine Nexent 构建的可决策、可校准智能体｜"
    "面向华为昇腾 Ascend 910B 集群的任务准入评估、多模态数据资产认知、"
    "实测反馈校准、低碳窗口排程与全链路审计"
)

with st.expander("⚠️ 演示环境与数据真实性声明（评审请先读）", expanded=False):
    st.markdown(
        """
| 数据类别 | 可信度 | 说明 |
|---|---|---|
| 资源快照 | `synthetic` | 常量快照（32 张），**不是**真实集群监控，也不构成未来资源承诺 |
| 耗时基准 | `synthetic` → `measured` | 内置 60 条演示样本；用户回填的实测样本达 10 条后接管基准 |
| 碳强度曲线 | `derived` | 日内形状为演示假设；年均值锚定青海 2023 官方因子 0.1796 kgCO2/kWh（`published`） |
| 分时电价 | `derived` | 典型算力枢纽峰谷规则假设，不是真实结算电价 |
| 绿电占比 | `derived` | 由碳强度单调映射推算，不是绿电计量数据 |
| 公开回放数据 | `published` | GB 碳时序、Eagle 作业、SPEC 功率、青海官方因子；仅用于方法验证，**不是**同一昇腾机房的生产数据 |

准入结论是**策略建议**，不代表已接单、已调度或已预约资源；
碳排/电费差异是假设条件下的估算，不代表已实现实际减排或实际结算。
        """
    )

# ============================================================
# 会话状态管理
# ============================================================
WIDGET_KEYS = {
    "task_type": "w_task_type",
    "model_name": "w_model_name",
    "workload_size": "w_workload_size",
    "device_count": "w_device_count",
    "deadline_hours": "w_deadline_hours",
    "max_wait_hours": "w_max_wait_hours",
    "power_kw": "w_power_kw",
    "schedule_strategy": "w_strategy",
}

DEFAULT_STATE = {
    "prediction": None,
    "prediction_inputs": None,
    "prediction_error": None,
    "agent_result": None,
    "agent_prompt": None,
    "agent_error": None,
    "w_task_type": "batch_inference",
    "w_model_name": "demo_model",
    "w_workload_size": 10000,
    "w_device_count": 8,
    "w_deadline_hours": 8.0,
    "w_max_wait_hours": 6.0,
    "w_power_kw": 2.0,
    "w_strategy": "🌱 绿色低碳优先 (最大化移峰消纳波谷绿电)",
    "w_custom_task": "",
    "w_custom_model": "",
    "pending_eval_patch": None,
}

for key, default in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default

TASK_TYPE_OPTIONS = ["batch_inference", "lora_finetune", "embedding", "pretrain"]
MODEL_NAME_OPTIONS = ["demo_model", "qwen2.5-72b", "deepseek-r1-32b", "pangu_alpha"]
DEVICE_COUNT_OPTIONS = [1, 2, 4, 8, 16, 32, 64, 128]
STRATEGY_OPTIONS = [
    "🌱 绿色低碳优先 (最大化移峰消纳波谷绿电)",
    "⏱️ SLA 敏捷交付优先 (最快时间完成)",
    "💰 经济电价优先 (避开尖峰高电价区间)",
]


def to_json(data):
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def normalize_tool_result(value):
    """规范化工具执行结果。"""
    if isinstance(value, Mapping):
        return dict(value)

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            return value

    return value


def apply_pending_patch() -> None:
    """把反事实方案写入表单状态。

    必须在控件实例化之前执行：Streamlit 不允许控件创建后再改它的 session_state。
    """
    patch = st.session_state.pop("pending_eval_patch", None)
    if not patch:
        return

    for field, value in patch.items():
        key = WIDGET_KEYS.get(field)
        if key:
            st.session_state[key] = value


# ============================================================
# 结果渲染
# ============================================================
def render_agent_result(agent_result):
    """智能体交互结果与 MCP 工具链路可视化。"""
    if not isinstance(agent_result, Mapping):
        st.error("智能体返回格式异常。")
        st.write(agent_result)
        return

    st.markdown("### 🤖 Nexent 决策推理解答")
    st.caption("大模型生成的综合建议；工程指标以底层工具调用记录与评估凭据为准。")

    answer = agent_result.get("answer")
    if not answer:
        st.warning("本次未收到可展示的最终回答（可能是步数耗尽或模型未返回 final_answer）。")
    else:
        st.markdown(answer)

    calls = agent_result.get("tool_calls", [])
    if not isinstance(calls, list):
        calls = []

    st.divider()
    st.markdown("### 🛠️ 工具调用审计 (Audit Trail)")
    st.metric("本次实际执行工具调用次数", len(calls))

    if not calls:
        st.warning("本次未触发业务工具调用（若处于参数追问澄清环节，属于正常状态）。")

    for index, call in enumerate(calls, start=1):
        if not isinstance(call, Mapping):
            continue

        tool_name = call.get("tool", "未知工具")
        arguments = call.get("arguments", {})
        tool_result = normalize_tool_result(call.get("result"))

        with st.expander(f"【步骤 {index}】`{tool_name}`", expanded=True):
            st.markdown("**输入参数：**")
            st.json(arguments)

            st.markdown("**执行输出：**")

            if tool_name == "evaluate_demo_task" and isinstance(tool_result, Mapping):
                from result_view import render_evaluation as rv_render_evaluation

                rv_render_evaluation(
                    tool_result,
                    inputs=arguments,
                    key_prefix=f"agent_call_{index}",
                )

            elif tool_name == "query_demo_resources" and isinstance(tool_result, Mapping):
                available = tool_result.get("available_npu")
                st.metric("当前模拟可用 Ascend 910B 算力单元", f"{available} 张")
                st.caption(
                    f"快照时刻 {tool_result.get('observed_at', '—')}；"
                    "这是模拟常量快照，不是实时监控。"
                )
                st.json(dict(tool_result))

            elif tool_name == "submit_task_feedback" and isinstance(tool_result, Mapping):
                feedback_data = tool_result.get("feedback", tool_result)
                if tool_result.get("status") == "ok":
                    st.success("✅ 实测反馈已写入闭环库。")
                elif feedback_data.get("duplicate"):
                    st.warning("⚠️ 该评估单已登记过反馈，本次未重复计入偏差统计。")
                else:
                    st.error(f"反馈写入失败：{tool_result.get('warning')}")

                col_a, col_b = st.columns(2)
                col_a.write(f"• **关联单号**：`{feedback_data.get('evaluation_id', '—')}`")
                col_a.write(f"• **实测耗时**：`{feedback_data.get('actual_duration_min')} 分钟`")

                dev_pct = feedback_data.get("duration_deviation_pct")
                col_b.write(
                    f"• **相对原始 P80 偏差**："
                    + (f"`{dev_pct:+.1f}%`" if dev_pct is not None else "无基准，未计算")
                )
                col_b.write(
                    f"• **SLA**：{'⚠️ 违约' if feedback_data.get('deadline_missed') else '✅ 达标'}"
                    f"（依据：`{feedback_data.get('sla_basis', '未知')}`）"
                )
                st.caption(
                    "实测样本来自提交方回填，系统未验证真实性；"
                    f"回写基准库：{'是' if feedback_data.get('benchmark_written') else '否'}。"
                )

            elif tool_name == "query_model_deviations" and isinstance(tool_result, Mapping):
                st.markdown("#### 📊 预测偏差与 SLA 履约看板")
                rows = tool_result.get("data", [])
                if rows:
                    st.dataframe(rows, width="stretch", hide_index=True)
                    st.caption("偏差 =（实测耗时 − 原始 P80）/ 原始 P80；样本来自用户回填，未核验。")
                else:
                    st.info("暂无偏差统计数据。")

            else:
                if isinstance(tool_result, Mapping):
                    st.json(dict(tool_result))
                else:
                    st.write(tool_result)

    st.download_button(
        "📥 下载智能体结果与审计记录",
        data=to_json({
            "prompt": st.session_state.agent_prompt,
            "agent_result": agent_result,
        }),
        file_name="agent_audit_result.json",
        mime="application/json",
        key="download_agent_result",
    )


def render_evaluation(result, inputs=None, key_prefix="evaluation"):
    from result_view import render_evaluation as rv_render_evaluation

    rv_render_evaluation(result, inputs=inputs, show_raw=True)


# ============================================================
# 页面导航
# ============================================================
tab_predict, tab_agent, tab_assets, tab_official, tab_history, tab_info = st.tabs([
    "🎯 任务准入评估",
    "🤖 Nexent 决策智能体",
    "📚 数据资产与知识图谱",
    "📊 公开数据核验",
    "🔄 历史中心与闭环反馈",
    "📖 说明与评审对照",
])

# ============================================================
# Tab 1: 任务准入评估
# ============================================================
with tab_predict:
    apply_pending_patch()

    st.subheader("昇腾集群任务准入评估")
    st.caption(
        "直接调用决策内核：资源门禁 → 证据门禁 → SLA 门禁，再在候选窗口内做低碳/低价寻优。"
    )

    st.markdown("##### ⚡ 演示场景（点击自动填入表单）")
    c_btn1, c_btn2, c_btn3, c_btn4 = st.columns(4)

    if c_btn1.button("🌟 用例 1：低碳移峰排程", width="stretch"):
        st.session_state.update({
            "w_task_type": "batch_inference",
            "w_model_name": "demo_model",
            "w_workload_size": 10000,
            "w_device_count": 8,
            "w_deadline_hours": 8.0,
            "w_max_wait_hours": 6.0,
            "w_power_kw": 2.0,
            "w_strategy": STRATEGY_OPTIONS[0],
        })
        st.rerun()

    if c_btn2.button("🛡️ 用例 2：防御性拦截", width="stretch"):
        st.session_state.update({
            "w_task_type": "batch_inference",
            "w_model_name": "demo_model",
            "w_workload_size": 10000,
            "w_device_count": 8,
            "w_deadline_hours": 1.0,
            "w_max_wait_hours": 0.5,
            "w_power_kw": 2.0,
            "w_strategy": STRATEGY_OPTIONS[0],
        })
        st.rerun()

    if c_btn3.button("🔄 用例 3：校准改变结论", width="stretch"):
        st.session_state.update({
            "w_task_type": "batch_inference",
            "w_model_name": "demo_model",
            "w_workload_size": 10000,
            "w_device_count": 8,
            "w_deadline_hours": 1.5,
            "w_max_wait_hours": 0.0,
            "w_power_kw": 2.0,
            "w_strategy": STRATEGY_OPTIONS[0],
        })
        st.rerun()

    if c_btn4.button("⚡ 用例 4：DeepSeek 高吞吐", width="stretch"):
        st.session_state.update({
            "w_task_type": "batch_inference",
            "w_model_name": "deepseek-r1-32b",
            "w_workload_size": 50000,
            "w_device_count": 16,
            "w_deadline_hours": 12.0,
            "w_max_wait_hours": 8.0,
            "w_power_kw": 5.6,
            "w_strategy": STRATEGY_OPTIONS[0],
        })
        st.rerun()

    st.caption(
        "碳强度曲线按**北京时间**锚定，因此不同时段点击同一用例，推荐窗口与节碳比例会不同；"
        "文档中的“等待 300 分钟、0.70→0.24 kgCO2（-65.7%）”对应北京时间 07:44 的示例。"
    )

    # 用例 3 依赖 5 条同规格反馈，否则“校准改变结论”看不出来
    try:
        calibration_samples = int(
            get_calibration_stats(
                task_type="batch_inference",
                model_name="demo_model",
                device_count=8,
                workload_size=10000,
            ).get("sample_count")
            or 0
        )
    except Exception:
        calibration_samples = 0

    with st.expander(
        f"🧪 用例 3 的闭环样本：当前 {calibration_samples}/5 条"
        + ("（已满足校准门槛）" if calibration_samples >= 5 else "（不足 5 条时不会触发校准）"),
        expanded=calibration_samples < 5,
    ):
        st.caption(
            "演示用反馈为预置的 synthetic 回填样本（标注 measured_unverified），"
            "只用于展示“5 条门槛 + 1.35 上限”的校准链路；真实使用时请通过历史中心录入实际耗时。"
        )
        if st.button("注入 5 条演示反馈（12%–18% 正偏差）", key="seed_demo_feedback_btn"):
            from seed_benchmark_data import seed_demo_feedback

            written = seed_demo_feedback()
            st.success(f"演示反馈已就绪：新增 {written} 条（重复提交不会重复计数）。")
            st.rerun()
        if calibration_samples >= 5:
            st.info(
                "已满足门槛：再次运行用例 3，基准 P80=82 分钟会被上浮到约 95 分钟，"
                "在 90 分钟截止时间下由 accept 变为 reject。"
            )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            selected_task_type = st.selectbox(
                "MindSpore 作业类型 (Task Type)",
                options=TASK_TYPE_OPTIONS,
                key="w_task_type",
                help="内置演示历史只覆盖 batch_inference；其他类型会返回 insufficient_data。",
            )
            custom_task = st.text_input(
                "自定义作业类型（可选，留空则用下拉值）",
                key="w_custom_task",
                placeholder="例如 embedding",
            )

            selected_model_name = st.selectbox(
                "部署模型 (ModelArts 托管)",
                options=MODEL_NAME_OPTIONS,
                key="w_model_name",
                help="切换模型会改变匹配历史，耗时证据可能不足。",
            )
            custom_model = st.text_input(
                "自定义模型标识（可选，留空则用下拉值）",
                key="w_custom_model",
                placeholder="例如 my-finetuned-7b",
            )

            workload_size = st.number_input(
                "批处理规模 (items)",
                min_value=1,
                max_value=100_000_000,
                step=1000,
                key="w_workload_size",
                help="必须与历史样本完全一致才会匹配；不跨规模外推。",
            )

            device_count = st.selectbox(
                "申请华为昇腾 Ascend 910B 算力单元 (张)",
                options=DEVICE_COUNT_OPTIONS,
                key="w_device_count",
                help="模拟快照可用 32 张；超过会被资源门禁拦截。",
            )

        with col2:
            deadline_hours = st.number_input(
                "相对截止时间（小时内必须完成）",
                min_value=0.1,
                max_value=48.0,
                step=0.5,
                key="w_deadline_hours",
            )
            max_wait_hours = st.number_input(
                "最大允许移峰等待时长（小时）",
                min_value=0.0,
                max_value=48.0,
                step=0.5,
                key="w_max_wait_hours",
            )
            power_kw = st.number_input(
                "任务总平均功率假设（kW）",
                min_value=0.01,
                max_value=100_000.0,
                step=0.1,
                key="w_power_kw",
                help="整个作业的总平均功率，不是单卡功率；用于积分能耗与碳排。",
            )
            schedule_strategy = st.selectbox(
                "调度优化目标偏好",
                options=STRATEGY_OPTIONS,
                key="w_strategy",
                help="只影响候选窗口的加权排序，不影响三道门禁是否通过。",
            )

        power_confirmed = st.checkbox(
            "我已确认上述功率是整个任务的总平均功率假设，并非单卡功率。",
            value=True,
        )

        submitted = st.form_submit_button("🚀 开始准入评估", type="primary", width="stretch")

    if submitted:
        st.session_state.prediction = None
        st.session_state.prediction_inputs = None
        st.session_state.prediction_error = None

        if not power_confirmed:
            st.session_state.prediction_error = "请先勾选确认任务总平均功率假设。"
        else:
            inputs = {
                "task_type": (custom_task.strip() or selected_task_type),
                "model_name": (custom_model.strip() or selected_model_name),
                "workload_size": int(workload_size),
                "device_count": int(device_count),
                "deadline_hours": float(deadline_hours),
                "max_wait_hours": float(max_wait_hours),
                "power_kw": float(power_kw),
                "schedule_strategy": schedule_strategy,
            }
            st.session_state.prediction_inputs = inputs

            try:
                with st.spinner("正在执行门禁校验与时序寻优……"):
                    result = evaluate_task(**inputs)
                st.session_state.prediction = result
            except ValueError as error:
                st.session_state.prediction_error = str(error)
            except Exception:
                st.session_state.prediction_error = "业务评估发生未预期异常，请检查终端日志。"
                import logging

                logging.getLogger(__name__).exception("Structured evaluation failed")

    if st.session_state.prediction_error:
        st.error(st.session_state.prediction_error)

    result = st.session_state.prediction
    if result is not None:
        st.divider()
        with st.expander("查看本次评估入参快照"):
            st.json(st.session_state.prediction_inputs)

        render_evaluation(
            result,
            inputs=st.session_state.prediction_inputs,
            key_prefix="structured",
        )

        evaluation_id = (
            result.get("evaluation_id", "evaluation")
            if isinstance(result, Mapping)
            else "evaluation"
        )
        st.download_button(
            "📥 下载评估结果 JSON",
            data=to_json({"inputs": st.session_state.prediction_inputs, "result": result}),
            file_name=f"{evaluation_id}.json",
            mime="application/json",
            key="download_prediction",
        )

# ============================================================
# Tab 2: Nexent 决策智能体
# ============================================================
with tab_agent:
    st.subheader("ModelEngine Nexent 决策智能体与工具执行溯源")
    st.caption(
        "自然语言下发调度意图，智能体自主完成参数对齐、可行性评估、反馈录入与看板查询；"
        "所有业务数字只能来自真实工具返回值。"
    )

    last_eval_id = None
    last_prediction = st.session_state.get("prediction")
    if isinstance(last_prediction, Mapping):
        last_eval_id = last_prediction.get("evaluation_id")

    col_prompt_1, col_prompt_2 = st.columns([3, 1])
    with col_prompt_2:
        st.markdown("**常用指令模板：**")
        if st.button("📋 填入 demo_model 评估", width="stretch"):
            st.session_state["agent_prompt_input"] = (
                "请评估一个 MindSpore batch_inference 任务：模型为 demo_model，"
                "规模 10000 items，需要 8 张华为昇腾 Ascend 910B 算力单元，从现在起 8 小时内完成，"
                "最多等待 6 小时，我确认采用任务总平均功率 2 kW 作为评估假设。"
                "请比较立即启动与允许等待方案，并说明数据来源。"
            )
            st.rerun()
        if st.button("🌟 填入 Qwen-72B 批推理评估", width="stretch"):
            st.session_state["agent_prompt_input"] = (
                "请评估一个 MindSpore batch_inference 任务：模型为 qwen2.5-72b，"
                "任务规模 20000 items，需要 8 张华为昇腾 Ascend 910B 算力单元，从现在起 8 小时内完成，"
                "最多等待 6 小时，任务总平均功率假设为 3.5 kW。请生成绿电波谷调度建议。"
            )
            st.rerun()
        if st.button("📝 填入实测耗时反馈", width="stretch"):
            if last_eval_id:
                st.session_state["agent_prompt_input"] = (
                    f"评估单号 {last_eval_id} 的任务实际跑了 108 分钟，"
                    "请帮我登记实测反馈，纳入闭环库。"
                )
            else:
                st.session_state["agent_prompt_input"] = (
                    "我这边的 batch_inference 任务跑完了，模型 demo_model、8 张卡、"
                    "规模 10000 items，实际耗时 108 分钟，请登记实测反馈。"
                )
            st.rerun()
        if st.button("📊 填入看板查询指令", width="stretch"):
            st.session_state["agent_prompt_input"] = (
                "请查询全局模型预测偏差与 SLA 履约统计看板。"
            )
            st.rerun()

    with col_prompt_1:
        prompt = st.text_area(
            "输入用户请求",
            height=150,
            key="agent_prompt_input",
            placeholder=(
                "例如：请评估 batch_inference / demo_model / 10000 items / 8 卡，"
                "8 小时内完成，最多等待 6 小时，总平均功率 2 kW。"
            ),
        )

    if last_eval_id:
        st.caption(f"当前最近一次评估单号：`{last_eval_id}`（可用于反馈录入）。")

    if st.button("🚀 运行 Nexent 智能体", type="primary", key="run_agent_button"):
        st.session_state.agent_result = None
        st.session_state.agent_prompt = None
        st.session_state.agent_error = None

        if not prompt.strip():
            st.session_state.agent_error = "请输入有效的调度意图。"
        else:
            st.session_state.agent_prompt = prompt.strip()
            try:
                from agent_service import run_agent

                with st.spinner("Nexent 智能体正在解析意图并执行工具……"):
                    agent_result = run_agent(prompt.strip())

                if not isinstance(agent_result, Mapping):
                    raise TypeError("run_agent 返回值必须包含 answer 与 tool_calls。")

                st.session_state.agent_result = dict(agent_result)

            except ImportError:
                st.session_state.agent_error = (
                    "当前部署未安装 Nexent / 智能体依赖（公开演示版）。"
                    "核心评估、公开数据、历史中心可正常使用；智能体演示请见视频或本地完整环境。"
                )
            except Exception:
                st.session_state.agent_error = (
                    "智能体运行失败。请检查终端日志，并确认 .env 或 Streamlit Secrets 中的 "
                    "LLM_API_BASE / LLM_API_KEY / LLM_MODEL_ID 正确。"
                )
                import logging

                logging.getLogger(__name__).exception("Nexent agent execution failed")

    if st.session_state.agent_error:
        st.error(st.session_state.agent_error)

    agent_result = st.session_state.agent_result
    if agent_result is not None:
        st.divider()
        with st.expander("本次提交给智能体的原始文本"):
            st.text(st.session_state.agent_prompt or "")

        render_agent_result(agent_result)

# ============================================================
# Tab 3: 公开数据核验
# ============================================================
with tab_assets:
    render_asset_tab()

with tab_official:
    render_official_data_tab()

# ============================================================
# Tab 4: 历史中心
# ============================================================
with tab_history:
    render_history_center()

# ============================================================
# Tab 5: 评审对照
# ============================================================
with tab_info:
    st.markdown(
        """
### 🏆 与赛题要求的技术对应关系

| 赛题要求 | 本项目做法 | 可验证位置 |
|---|---|---|
| 基于 ModelEngine Nexent 构建智能体 | `nexent.CoreAgent + OpenAIModel` 装配 4 个工具，提示词注入 `SKILL.md` 与 25 条业务规则，渲染后校验 | `agent_service.py` |
| 标准工具协议 | 同一组业务函数既注册为 smolagents 本地工具，也由 FastMCP 以 SSE 暴露（`green-compute-demo`），两处签名有回归测试守护 | `agent_service.py` / `mcp_server.py` |
| 可决策 | 资源 / 证据 / SLA 三道门禁，输出带 `reasons`、`next_actions`、`checks` 的 accept / reject / hold | `business._evaluate_validated` |
| 可校准 | 实测回填 → 偏差聚合 → 同规格 5 条起校准、系数 1.35 封顶 → 10 条实测样本接管基准 | `history_store.record_execution_feedback` |
| 绿色低碳 | 碳强度分段积分 + 分时电价积分，按策略加权在候选中选优，输出估算碳排/电费差异 | `business.integrate_window` |
| **公开数据可核验** | 碳曲线年均值锚定青海 2023 官方因子；GB 预测/实际回放量化预测损失；Eagle 7,643 条作业验证 P80 覆盖率与裕量折中 | `providers/official.py` / `官方公开数据应用案例.xlsx` |
| 工业级鲁棒 | 参数类型/范围校验、能源缺口与重叠拒绝、反馈幂等、凭据原子写入、数据哈希校验、离线可复现 | `test_business.py` 等 |

### 📋 状态码与准入决策

| 状态码 (`status`) | 含义 | 准入决策 | 处理策略 |
|---|---|---|---|
| `ok` | 资源、证据、时间均满足 | `accept` | 给出低碳/低价窗口 |
| `insufficient_data` | 缺少同规格历史 | `hold` | 提示补样本，不下“不可执行”结论 |
| `resource_insufficient` | 当前快照卡数不足 | `reject` | 防御性阻断，资源变化后重评 |
| `deadline_infeasible` | 按基准或校准耗时无法按期完成 | `reject` | 严控 SLA 底线 |
| `energy_data_invalid` | 能源曲线缺口/重叠 | 保留 `accept` | 只给资源与耗时结论，不出碳排数字 |
| `invalid_input` | 入参不合规 | 阻断 | 提示具体校验错误 |

### 🎯 演示建议路径（约 4 分钟）

1. **用例 1** → 建议接入，P50=68 / P80=82 分钟，推荐低碳窗口，查看估算碳排差异与核算底稿；
2. **用例 2** → 1 小时截止，触发 `deadline_infeasible`，展示拦截原因与反事实方案；
3. **注入 5 条演示反馈 → 用例 3** → 基准 82 分钟被校准到约 95 分钟，在 90 分钟截止下由 accept 变 reject；
4. **公开数据核验** → 青海因子对齐、GB 预测回放（平均捕获约 70%）、Eagle 的 P80 覆盖率 78.2% 与 1.35 上限依据；
5. **历史中心** → 查看偏差看板与基准样本覆盖率；
6. **智能体页签** → 自然语言复现同一流程，展开每个工具调用核对参数与返回值。

### ⚠️ 已知边界（不回避）

- 资源快照是常量，不预测未来；延迟启动前必须重查资源；
- 碳强度曲线的日内形状是假设，年均值锚定青海官方因子；电价、绿电占比为 derived，不能当实测；
- 公开回放数据（GB/Eagle/SPEC）不是同一昇腾机房的生产数据，只用于方法验证；
- 仅计运行期能耗，不含等待期能耗与机房 PUE；PUE 1.15 仅作敏感性；
- P80 是经验分位数，不是完成概率或 SLA 保证；
- 候选窗口为 30 分钟网格离散枚举，不保证全局最优；
- 实测反馈由用户回填，系统未核验真实性，也未接入真实监控。
        """
    )

st.divider()
st.caption(
    "绿算智策 · AscendGreen ｜ "
    "本页所有业务数值均来自 business.py 的同一次评估结果，界面不重复计算。"
)
