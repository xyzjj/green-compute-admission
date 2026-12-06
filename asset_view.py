"""赛题3 数据资产页：多模态目录、本体/图谱、检索-推理与引用。"""
from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

import asset_store
import knowledge_graph as kg


def _asset_rows(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "资产编号": item["asset_id"],
            "标题": item["title"],
            "模态": item["modality"],
            "来源": item["source_type"],
            "信任级别": item["trust_level"],
            "实体数": len(item.get("entities", [])),
            "SHA-256": item["sha256"][:12] + "…",
            "校验": "✅" if item["hash_ok"] else "❌",
        }
        for item in items
    ]


def _render_catalog() -> None:
    items = asset_store.catalog()
    st.markdown("#### 1. 多模态资产目录")
    st.caption(
        "文本、表格、图像统一登记为资产：模态、来源、信任级别、实体标注与 SHA-256 一并入库；"
        "图像以描述/关键词参与检索，不伪装成 OCR 或视觉模型。"
    )
    st.dataframe(_asset_rows(items), width="stretch", hide_index=True)

    labels = {f"{item['asset_id']}｜{item['title']}（{item['modality']}）": item["asset_id"] for item in items}
    selected = st.selectbox("选择资产查看", options=list(labels), key="asset_preview_select")
    asset_id = labels[selected]
    data = asset_store.preview(asset_id)
    if data["status"] != "ok":
        st.error(f"资产读取失败：{data}")
        return
    item = data["asset"]
    with st.container(border=True):
        st.markdown(f"**{item['title']}** ｜ `{item['asset_id']}` ｜ 模态：`{item['modality']}`")
        st.caption(item.get("description", ""))
        if data["kind"] == "image":
            st.image(
                data["path"],
                caption=item["title"],
                width="stretch",
                alt=item["title"],
            )
        elif data["kind"] == "table":
            st.dataframe(data["rows"], width="stretch", hide_index=True)
        else:
            st.markdown(data["text"])

        with st.expander("资产元数据 / 哈希 / 实体标注"):
            st.json({
                "asset_id": item["asset_id"],
                "path": item["path"],
                "modality": item["modality"],
                "source_type": item["source_type"],
                "trust_level": item["trust_level"],
                "sha256": item["sha256"],
                "bytes": item["bytes"],
                "entities": item.get("entities", []),
                "keywords": item.get("keywords", []),
                "hash_ok": item["hash_ok"],
            })
            st.caption(
                "哈希用于识别资产内容变化，不等于防篡改签名；"
                "来源与信任级别由清单声明，系统不做外部真实性认证。"
            )


def _render_graph() -> None:
    st.markdown("#### 2. 领域本体与知识图谱")
    st.caption(
        "本体包含 9 类实体、13 类关系：任务—模型—设备—站点—碳因子—政策—合同—指标—资产。"
        "图谱用于把“工单条款、设备口径、碳因子来源、SLA 约束”串成可解释路径。"
    )

    stats = kg.stats()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("实体", stats["entities"])
    col2.metric("关系", stats["relations"])
    col3.metric("实体类型", stats["entity_types"])
    col4.metric("关系类型", stats["relation_types"])

    entity_ids = list(kg.ENTITIES)
    root = st.selectbox(
        "以哪个实体为中心",
        options=entity_ids,
        index=entity_ids.index("Task:T001"),
        key="kg_root",
    )
    depth = st.slider("展开跳数", min_value=1, max_value=3, value=2, key="kg_depth")
    st.markdown("```mermaid\n" + kg.to_mermaid(root, depth) + "\n```")

    with st.expander("关系明细（可核对每条边）"):
        st.dataframe(kg.relation_table(root, depth), width="stretch", hide_index=True)

    st.markdown("##### 路径查询：从一个实体走到另一个实体")
    col_a, col_b = st.columns(2)
    source = col_a.selectbox(
        "起点", options=entity_ids, index=entity_ids.index("Task:T001"), key="kg_source"
    )
    target = col_b.selectbox(
        "终点",
        options=entity_ids,
        index=entity_ids.index("CarbonFactor:QH2023"),
        key="kg_target",
    )
    path = kg.find_path(source, target)
    if path:
        st.success(" → ".join(path))
        st.dataframe(kg.path_with_relations(path), width="stretch", hide_index=True)
    else:
        st.warning("这两个实体之间没有路径；不要为了“看起来连通”而补一条假关系。")

    st.markdown("##### 半自动本体抽取（规则候选 + 人工确认）")
    st.caption(
        "低资源场景下不追求全自动：先从资产文本抽取实体提及与候选三元组，再人工确认。"
        "候选不会自动写入图谱，避免把抽取错误当成事实。"
    )
    labels = {f"{item['asset_id']}｜{item['title']}": item["asset_id"] for item in asset_store.catalog()}
    selected = st.selectbox("选择待抽取资产", options=list(labels), key="kg_extract_asset")
    data = asset_store.preview(labels[selected])
    if data["status"] != "ok":
        st.error(f"资产读取失败：{data}")
        return
    if data["kind"] == "table":
        text = "\n".join("；".join(f"{k}={v}" for k, v in row.items()) for row in data["rows"])
    elif data["kind"] == "image":
        item = data["asset"]
        text = f"{item['title']} {item.get('description', '')} {' '.join(item.get('keywords', []))}"
    else:
        text = data["text"]

    mentions = kg.extract_entity_mentions(text)
    triples = kg.candidate_triples(text)
    if mentions:
        st.markdown("**实体提及**")
        st.dataframe(mentions, width="stretch", hide_index=True)
    else:
        st.info("未抽到已登记实体；可人工补充本体或调整抽取规则。")
    if triples:
        st.markdown("**候选三元组（待人工确认）**")
        st.dataframe(triples, width="stretch", hide_index=True)
    else:
        st.caption("没有形成候选三元组；这是正常的低资源情况，不强行生成关系。")


def _render_rag() -> None:
    st.markdown("#### 3. 检索-推理问答（带引用）")
    st.caption(
        "BM25 检索资产片段 → 识别意图 → 沿图谱走路径 → 用模板合成答案并附引用。"
        "不调用大模型，答案只来自资产与图谱，避免“看起来懂、其实在编”。"
    )
    examples = [
        "SLA 违约怎么处理？",
        "青海碳因子是多少，能用于日内排程吗？",
        "910B 的 2.0 kW 是单卡功率吗？",
        "demo_model 8 卡 10000 条的 P80 是多少？",
    ]
    st.caption("示例：" + " ｜ ".join(examples))

    with st.form("asset_rag_form", border=False):
        query = st.text_input(
            "输入问题",
            value="SLA 违约怎么处理？",
            key="asset_query_input",
            placeholder="例如：青海碳因子能不能用于日内排程？",
        )
        submitted = st.form_submit_button("检索并回答", type="primary")

    if submitted:
        if not query.strip():
            st.warning("请输入问题。")
        else:
            st.session_state["asset_rag_result"] = asset_store.answer_with_citations(query)

    result = st.session_state.get("asset_rag_result")
    if not result:
        return

    st.markdown(f"**问题**：{result['query']}")
    st.markdown(result["answer"])
    st.caption(result["note"])
    if result.get("path_text"):
        st.markdown(f"**图谱路径**：`{result['path_text']}`")

    citations = result.get("citations", [])
    if citations:
        st.markdown("**引用资产**")
        st.dataframe(
            [
                {
                    "引用": item["citation"],
                    "资产": item["asset_id"],
                    "标题": item["title"],
                    "模态": item["modality"],
                    "来源": item["source_type"],
                    "相关度": item["score"],
                    "路径": item["path"],
                }
                for item in citations
            ],
            width="stretch",
            hide_index=True,
        )
        with st.expander("查看检索片段原文"):
            for item in citations:
                st.markdown(f"**{item['citation']}**（{item['title']}）")
                st.text(item["text"])
    else:
        st.warning("没有检索到足够证据；系统不编造答案。")


def render_asset_tab() -> None:
    st.subheader("📚 数据资产与知识图谱")
    st.caption(
        "对应赛题3：多模态异构数据资产 → 统一资产标识 → 本体/知识图谱 → 检索-推理与引用 → "
        "MCP/Skills 编排。这里是可复核的资产层，不是只给智能体“喂一段提示词”。"
    )
    st.caption(
        "完整项目中同一组 `search_data_assets` / `query_knowledge_graph` 也注册在 `mcp_server.py`，"
        "外部宿主可经 SSE 调用；本页用本地函数保证离线演示。"
    )

    stats = asset_store.catalog_stats()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("数据资产", stats["total"])
    col2.metric("模态", len(stats["modalities"]), help=", ".join(f"{k}:{v}" for k, v in stats["modalities"].items()))
    col3.metric("图谱实体", stats["graph"]["entities"])
    col4.metric("哈希一致", f"{stats['hash_ok']}/{stats['total']}")

    if stats["hash_bad"]:
        st.error("以下资产哈希不一致，检索会跳过它们：" + "、".join(stats["hash_bad"]))
    else:
        st.success("8 个资产的 SHA-256 全部一致；引用可以回到文件复核。")

    view = st.segmented_control(
        "资产视图",
        options=["资产目录", "本体与图谱", "检索-推理"],
        default="资产目录",
        key="asset_view_mode",
    )
    if view == "资产目录":
        _render_catalog()
    elif view == "本体与图谱":
        _render_graph()
    else:
        _render_rag()
