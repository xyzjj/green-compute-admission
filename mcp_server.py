"""
mcp_server.py
FastMCP 服务（SSE，默认 0.0.0.0:8001），把同一组业务函数暴露为标准 MCP 工具，
供外部宿主（如 Nexent 的远程 MCP 配置）接入。

与 agent_service 中的本地工具保持一致：两处签名由 test_tool_contract.py 守护，
避免“MCP 文档一套、智能体工具另一套”的漂移。
"""
import logging
from typing import Any, Dict, Optional

from mcp.server.fastmcp import FastMCP

from business import (
    evaluate_task,
    get_model_deviation_analytics,
    query_resources,
    submit_execution_feedback,
)
from asset_store import (
    answer_with_citations as _answer_with_citations,
    search_assets as _search_assets,
)
import knowledge_graph as _kg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = FastMCP(
    "green-compute-demo",
    host="0.0.0.0",
    port=8001,
)


# ============================================================
# 1. 资源状态查询
# ============================================================

@mcp.tool()
def query_demo_resources() -> Dict[str, Any]:
    """查询模拟 NPU 资源快照。结果不代表真实集群监控、未来资源承诺或资源预约。"""
    return query_resources()


# ============================================================
# 2. 事前任务评估与绿色排程
# ============================================================

@mcp.tool()
def evaluate_demo_task(
    task_type: str,
    model_name: str,
    workload_size: int,
    device_count: int,
    deadline_hours: float,
    max_wait_hours: float,
    power_kw: float,
) -> Dict[str, Any]:
    """评估模拟任务的资源可行性、历史耗时、偏差校准余量和候选启动方案。

    :param task_type: 任务类型，如 batch_inference
    :param model_name: 模型名称（如 demo_model）
    :param workload_size: 任务规模（单位：items）
    :param device_count: 申请设备卡数
    :param deadline_hours: 允许截止时间（小时，0–48）
    :param max_wait_hours: 允许最长延迟等待时间（小时，0–48）
    :param power_kw: 任务总平均功率假设（kW，不是单卡功率）
    """
    try:
        return evaluate_task(
            task_type=task_type,
            model_name=model_name,
            workload_size=workload_size,
            device_count=device_count,
            deadline_hours=deadline_hours,
            max_wait_hours=max_wait_hours,
            power_kw=power_kw,
        )
    except ValueError as exc:
        logger.info("Task evaluation rejected invalid input: %s", exc)
        return {"status": "invalid_input", "warning": str(exc)}


# ============================================================
# 3. 事后执行反馈录入（闭环核心）
# ============================================================

@mcp.tool()
def submit_task_feedback(
    actual_duration_min: float,
    evaluation_id: Optional[str] = None,
    task_type: Optional[str] = None,
    model_name: Optional[str] = None,
    device_count: Optional[int] = None,
    workload_size: Optional[int] = None,
    actual_power_kw: Optional[float] = None,
    actual_start: Optional[str] = None,
    status: str = "success",
) -> Dict[str, Any]:
    """提交任务实际执行结果，驱动偏差校准与 SLA 履约闭环。

    提供 evaluation_id 时，任务类型/模型/卡数/工作量/截止时间会自动从评估凭据带出；
    没有单号时，必须显式提供 task_type、model_name、device_count 与 workload_size，
    否则无法回写基准库。同一评估单只登记一次，重复提交返回 duplicate。

    :param actual_duration_min: 实际执行耗时（分钟）
    :param evaluation_id: 关联的事前评估单号（可选，如 eval-xxx）
    :param task_type: 任务类型（无单号时需要）
    :param model_name: 模型名称（无单号时需要）
    :param device_count: 运行使用的设备卡数（无单号时需要）
    :param workload_size: 任务规模 items（回写基准库需要）
    :param actual_power_kw: 实际平均功率（kW，可选）
    :param actual_start: 实际启动时刻（ISO 8601，可选）
    :param status: 执行结果（success / failed / timeout）
    """
    try:
        feedback = submit_execution_feedback(
            evaluation_id=evaluation_id.strip() if evaluation_id else None,
            actual_duration_min=float(actual_duration_min),
            actual_power_kw=float(actual_power_kw) if actual_power_kw is not None else None,
            actual_start=actual_start.strip() if isinstance(actual_start, str) and actual_start.strip() else None,
            status=status,
            task_type=task_type.strip() if task_type else None,
            model_name=model_name.strip() if model_name else None,
            device_count=int(device_count) if device_count is not None else None,
            workload_size=int(workload_size) if workload_size is not None else None,
        )
        return {
            "status": "duplicate" if feedback.get("duplicate") else "ok",
            "message": (
                "该评估单已登记过反馈，本次未重复计入统计。"
                if feedback.get("duplicate")
                else "执行反馈已归档，并纳入下一次同规格评估的偏差校准。"
            ),
            "feedback": feedback,
        }
    except Exception as exc:
        logger.error("Failed to submit feedback: %s", exc)
        return {"status": "error", "message": f"录入反馈失败: {exc}"}


# ============================================================
# 4. 预测偏差统计与 SLA 看板
# ============================================================

@mcp.tool()
def query_model_deviations(
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """查询特定模型或全局的实测相对预估偏差与 SLA 履约统计。

    :param model_name: 指定模型名称（可选，留空返回全部模型）
    """
    try:
        analytics = get_model_deviation_analytics(
            model_name=model_name.strip() if model_name else None
        )
        return {
            "status": "ok",
            "total_configs": len(analytics),
            "data": analytics,
            "note": "偏差样本来自用户回填，系统未核验其真实性。",
        }
    except Exception as exc:
        logger.error("Failed to query deviations: %s", exc)
        return {"status": "error", "message": f"查询偏差统计失败: {exc}"}


# ============================================================
# 5. 原始历史记录导入（底层兜底）
# ============================================================

@mcp.tool()
def record_execution_feedback(
    task_type: str,
    model_name: str,
    workload_size: int,
    device_count: int,
    duration_minutes: float,
    status: str = "success",
    device_type: str = "SIMULATED_NPU",
) -> Dict[str, Any]:
    """底层工具：把一条原始运行耗时作为 measured 记录写入基准库（SQLite）。

    仅供批量补数与外部系统直连使用；正常闭环请优先用 submit_task_feedback，
    因为它还会计算偏差、判定 SLA 并写入 execution_feedbacks。

    :param device_type: 设备规格标签，默认 SIMULATED_NPU（本演示环境的拓扑标签）
    """
    from history_store import insert_history_row, connect_db, init_db
    from uuid import uuid4

    record_id = f"feedback-{uuid4().hex}"
    row = {
        "record_id": record_id,
        "task_type": task_type,
        "model_name": model_name,
        "workload_size": workload_size,
        "workload_unit": "items",
        "device_type": device_type,
        "device_count": device_count,
        "duration_minutes": duration_minutes,
        "status": status,
        "data_source": "measured",
    }

    try:
        init_db()
        conn = connect_db()
        try:
            with conn:
                insert_history_row(
                    conn,
                    row,
                    source_type="mcp_ingest",
                    source_reference="mcp:record_execution_feedback",
                    trust_level="measured_unverified",
                    verification_status="unverified",
                    trace_id=record_id,
                    quality_flags=["mcp_ingest"],
                )
        finally:
            conn.close()
    except Exception as exc:
        logger.exception("Execution feedback import failed")
        return {"status": "error", "warning": f"反馈写入失败: {exc}"}

    return {
        "status": "saved",
        "record_id": record_id,
        "data_source": "measured",
        "warning": (
            "记录来自外部提交，系统未验证真实性；"
            "该记录不参与 SLA 判定，只作为基准库样本。"
        ),
    }


@mcp.tool()
def search_data_assets(query: str, top_k: int = 5) -> Dict[str, Any]:
    """检索多模态数据资产（文本/表格/图像描述），返回带 asset_id 与 chunk_id 的引用。

    涉及合同条款、SLA、碳因子、设备功率口径、历史基准时，先检索资产，
    不要把记忆或常识当作企业证据。

    :param query: 自然语言问题，例如“SLA 违约怎么处理”
    :param top_k: 返回片段数，1–10
    """
    try:
        return _search_assets(query, top_k=max(1, min(int(top_k), 10)))
    except Exception as exc:
        logger.error("Asset search failed: %s", exc)
        return {"status": "error", "message": f"资产检索失败: {exc}"}


@mcp.tool()
def query_knowledge_graph(entity_id: str = "Task:T001", depth: int = 2) -> Dict[str, Any]:
    """查询领域知识图谱中某个实体的邻居、关系明细与 Mermaid 子图。

    用于把“任务—设备—站点—碳因子—政策—合同—指标—资产”串成可解释路径。

    :param entity_id: 实体 ID，例如 Task:T001、CarbonFactor:QH2023
    :param depth: 展开跳数，1–3
    """
    try:
        entity = _kg.get_entity(entity_id)
        if entity is None:
            return {
                "status": "not_found",
                "entity_id": entity_id,
                "available": list(_kg.ENTITIES),
            }
        depth = max(1, min(int(depth), 3))
        return {
            "status": "ok",
            "entity": entity,
            "neighbors": _kg.neighbors(entity_id, depth=depth),
            "relations": _kg.relation_table(entity_id, depth=depth),
            "mermaid": _kg.to_mermaid(entity_id, depth=depth),
            "stats": _kg.stats(),
        }
    except Exception as exc:
        logger.error("Knowledge graph query failed: %s", exc)
        return {"status": "error", "message": f"图谱查询失败: {exc}"}


@mcp.tool()
def retrieve_and_reason(query: str, top_k: int = 5) -> Dict[str, Any]:
    """检索资产并沿知识图谱推理，返回答案、引用与路径（规则合成，不调用大模型）。

    适合外部宿主直接获取“有引用、可复核”的资产问答结果。

    :param query: 自然语言问题
    :param top_k: 引用片段数，1–10
    """
    try:
        return _answer_with_citations(query, top_k=max(1, min(int(top_k), 10)))
    except Exception as exc:
        logger.error("Retrieve-and-reason failed: %s", exc)
        return {"status": "error", "message": f"检索推理失败: {exc}"}


if __name__ == "__main__":
    # MCP Python SDK 1.x；Nexent 远程 SSE 配置使用 http://<可达地址>:8001/sse
    mcp.run(transport="sse")
