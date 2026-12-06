"""领域本体与知识图谱：任务—模型—设备—站点—碳因子—政策—合同—指标—资产。

不依赖 networkx / graphviz，使用纯 Python 邻接表，便于在 Streamlit Cloud 和
离线环境运行；前端用 Mermaid 渲染。
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any, Dict, Iterable, List, Optional, Tuple

ENTITY_TYPES = {
    "Task": "任务",
    "Model": "模型",
    "Device": "设备",
    "Site": "站点",
    "CarbonFactor": "碳因子",
    "Policy": "政策",
    "Contract": "合同",
    "Metric": "指标",
    "Asset": "数据资产",
}

RELATION_TYPES = {
    "uses_model": "使用模型",
    "requires_device": "需要设备",
    "runs_on": "运行于",
    "located_at": "位于",
    "grid_factor": "电网因子",
    "defined_by": "由政策定义",
    "governed_by": "受合同约束",
    "has_metric": "关联指标",
    "references": "引用",
    "described_by": "由资产描述",
    "benchmarked_by": "由基准表支撑",
    "measured_by": "由时序表支撑",
    "visualized_by": "由图像表达",
}

# ---------------------------------------------------------------------------
# 本体实例（演示用；资产来自 assets/manifest.json）
# ---------------------------------------------------------------------------

ENTITIES: Dict[str, Dict[str, Any]] = {
    "Task:T001": {"type": "Task", "label": "任务 T001", "description": "batch_inference / demo_model / 10000 items / 8 卡"},
    "Model:demo_model": {"type": "Model", "label": "demo_model", "description": "演示模型"},
    "Model:qwen2.5-72b": {"type": "Model", "label": "qwen2.5-72b", "description": "扩展基准模型"},
    "Model:deepseek-r1-32b": {"type": "Model", "label": "deepseek-r1-32b", "description": "扩展基准模型"},
    "Model:pangu_alpha": {"type": "Model", "label": "pangu_alpha", "description": "扩展基准模型"},
    "Device:ASCEND_910B": {"type": "Device", "label": "昇腾 910B 八卡节点", "description": "示例配置，不是官方规格"},
    "Site:SITE-QH": {"type": "Site", "label": "青海海南州示例站点", "description": "演示站点 SITE-QH"},
    "Site:GB": {"type": "Site", "label": "英国电网（公开数据）", "description": "GB 碳时序回放站点"},
    "CarbonFactor:QH2023": {"type": "CarbonFactor", "label": "青海 2023 年均因子", "description": "0.1796 kgCO2/kWh（published）"},
    "Policy:QH-CARBON-2023": {"type": "Policy", "label": "青海碳因子口径", "description": "年均值锚定；日内形状为 derived"},
    "Policy:GB-CARBON": {"type": "Policy", "label": "GB 碳时序口径", "description": "96 段半小时预测/实际"},
    "Contract:SLA-2026-001": {"type": "Contract", "label": "SLA-2026-001", "description": "8 小时截止 / 6 小时等待 / 超期协商"},
    "Metric:P80": {"type": "Metric", "label": "P80 耗时", "description": "历史成功样本的 80 分位"},
    "Metric:SLA_BREACH": {"type": "Metric", "label": "SLA 违约", "description": "实际完成时间晚于截止"},
    "Metric:CARBON_INTENSITY": {"type": "Metric", "label": "碳强度", "description": "kgCO2/kWh"},
    "Asset:DOC-WO-001": {"type": "Asset", "label": "任务工单", "description": "assets/docs/workorder_t001.md"},
    "Asset:DOC-DEV-001": {"type": "Asset", "label": "设备配置卡", "description": "assets/docs/device_ascend_910b.md"},
    "Asset:DOC-SLA-001": {"type": "Asset", "label": "SLA 合同", "description": "assets/docs/sla_contract_sla001.md"},
    "Asset:DOC-CARBON-001": {"type": "Asset", "label": "碳因子说明", "description": "assets/docs/carbon_policy_qinghai.md"},
    "Asset:TAB-BENCH-001": {"type": "Asset", "label": "基准样本目录", "description": "assets/tables/benchmark_catalog.csv"},
    "Asset:TAB-GRID-001": {"type": "Asset", "label": "GB 碳时序表", "description": "assets/tables/grid_carbon_48h.csv"},
    "Asset:IMG-RACK-001": {"type": "Asset", "label": "拓扑图", "description": "assets/images/rack_topology.png"},
    "Asset:IMG-CURVE-001": {"type": "Asset", "label": "碳曲线图", "description": "assets/images/carbon_curve.png"},
}

RELATIONS: List[Tuple[str, str, str]] = [
    ("Task:T001", "uses_model", "Model:demo_model"),
    ("Task:T001", "requires_device", "Device:ASCEND_910B"),
    ("Task:T001", "governed_by", "Contract:SLA-2026-001"),
    ("Task:T001", "has_metric", "Metric:P80"),
    ("Task:T001", "described_by", "Asset:DOC-WO-001"),
    ("Device:ASCEND_910B", "runs_on", "Site:SITE-QH"),
    ("Device:ASCEND_910B", "described_by", "Asset:DOC-DEV-001"),
    ("Site:SITE-QH", "grid_factor", "CarbonFactor:QH2023"),
    ("CarbonFactor:QH2023", "defined_by", "Policy:QH-CARBON-2023"),
    ("CarbonFactor:QH2023", "has_metric", "Metric:CARBON_INTENSITY"),
    ("CarbonFactor:QH2023", "described_by", "Asset:DOC-CARBON-001"),
    ("Contract:SLA-2026-001", "references", "Policy:QH-CARBON-2023"),
    ("Contract:SLA-2026-001", "has_metric", "Metric:SLA_BREACH"),
    ("Contract:SLA-2026-001", "described_by", "Asset:DOC-SLA-001"),
    ("Model:demo_model", "benchmarked_by", "Asset:TAB-BENCH-001"),
    ("Model:qwen2.5-72b", "benchmarked_by", "Asset:TAB-BENCH-001"),
    ("Model:deepseek-r1-32b", "benchmarked_by", "Asset:TAB-BENCH-001"),
    ("Model:pangu_alpha", "benchmarked_by", "Asset:TAB-BENCH-001"),
    ("Site:SITE-QH", "visualized_by", "Asset:IMG-RACK-001"),
    ("CarbonFactor:QH2023", "visualized_by", "Asset:IMG-CURVE-001"),
    ("Site:GB", "measured_by", "Asset:TAB-GRID-001"),
    ("Site:GB", "grid_factor", "Metric:CARBON_INTENSITY"),
    ("Policy:GB-CARBON", "references", "Asset:TAB-GRID-001"),
]

_ADJ: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
for source, relation, target in RELATIONS:
    _ADJ[source].append((relation, target))
    _ADJ[target].append((f"~{relation}", source))


def stats() -> Dict[str, int]:
    return {
        "entities": len(ENTITIES),
        "relations": len(RELATIONS),
        "entity_types": len(ENTITY_TYPES),
        "relation_types": len(RELATION_TYPES),
    }


def get_entity(entity_id: str) -> Optional[Dict[str, Any]]:
    item = ENTITIES.get(entity_id)
    if item is None:
        return None
    return {"id": entity_id, **item}


def neighbors(entity_id: str, depth: int = 1) -> List[Dict[str, Any]]:
    """返回从实体出发、最多 depth 跳的邻居与路径。"""
    if entity_id not in ENTITIES:
        return []
    visited = {entity_id}
    queue = deque([(entity_id, 0, [entity_id])])
    output: List[Dict[str, Any]] = []
    while queue:
        current, level, path = queue.popleft()
        if level >= depth:
            continue
        for relation, target in _ADJ.get(current, []):
            if target in visited:
                continue
            visited.add(target)
            output.append({
                "source": current,
                "relation": relation.lstrip("~"),
                "direction": "out" if not relation.startswith("~") else "in",
                "target": target,
                "path": path + [target],
            })
            queue.append((target, level + 1, path + [target]))
    return output


def find_path(source: str, target: str) -> List[str]:
    """BFS 最短路径；返回实体 ID 列表，找不到返回空列表。"""
    if source not in ENTITIES or target not in ENTITIES:
        return []
    queue = deque([[source]])
    seen = {source}
    while queue:
        path = queue.popleft()
        current = path[-1]
        if current == target:
            return path
        for _, nxt in _ADJ.get(current, []):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(path + [nxt])
    return []


def path_with_relations(path: List[str]) -> List[Dict[str, str]]:
    output = []
    for left, right in zip(path, path[1:]):
        relation = next((rel.lstrip("~") for rel, target in _ADJ.get(left, []) if target == right), "related_to")
        output.append({"source": left, "relation": relation, "target": right})
    return output


def subgraph(entity_id: str = "Task:T001", depth: int = 2) -> Dict[str, List[str]]:
    """返回用于可视化的节点与边（去重）。"""
    if entity_id not in ENTITIES:
        return {"nodes": [], "edges": []}
    nodes = {entity_id}
    edges = set()
    queue = deque([(entity_id, 0)])
    seen = {entity_id}
    while queue:
        current, level = queue.popleft()
        if level >= depth:
            continue
        for relation, target in _ADJ.get(current, []):
            edges.add((current, relation.lstrip("~"), target))
            if target not in seen:
                seen.add(target)
                nodes.add(target)
                queue.append((target, level + 1))
    return {
        "nodes": sorted(nodes),
        "edges": [f"{s}|{r}|{t}" for s, r, t in sorted(edges)],
    }


def _mermaid_id(entity_id: str, index: int) -> str:
    return f"N{index}"


def to_mermaid(entity_id: str = "Task:T001", depth: int = 2) -> str:
    data = subgraph(entity_id, depth)
    if not data["nodes"]:
        return "graph LR\n  EMPTY[无数据]"
    index = {node: _mermaid_id(node, i) for i, node in enumerate(data["nodes"])}
    lines = ["graph LR"]
    for node in data["nodes"]:
        info = ENTITIES[node]
        label = f"{info['label']}<br/><small>{node}</small>"
        lines.append(f'  {index[node]}["{label}"]')
    for edge in data["edges"]:
        source, relation, target = edge.split("|")
        if source in index and target in index:
            lines.append(f"  {index[source]} -->|{relation}| {index[target]}")
    return "\n".join(lines)


def relation_table(entity_id: str = "Task:T001", depth: int = 2) -> List[Dict[str, str]]:
    data = subgraph(entity_id, depth)
    rows = []
    for edge in data["edges"]:
        source, relation, target = edge.split("|")
        rows.append({
            "头实体": source,
            "关系": relation,
            "关系含义": RELATION_TYPES.get(relation, relation),
            "尾实体": target,
            "尾实体类型": ENTITIES.get(target, {}).get("type", ""),
        })
    return rows


# ---------------------------------------------------------------------------
# 半自动本体抽取：规则 + 人工校验
# ---------------------------------------------------------------------------

_PATTERNS = [
    (re.compile(r"\bT\d{3}\b"), "Task"),
    (re.compile(r"\b(?:demo_model|qwen2\.5-72b|deepseek-r1-32b|pangu_alpha)\b"), "Model"),
    (re.compile(r"\b(?:ASCEND_910B|910B)\b"), "Device"),
    (re.compile(r"\bSITE-QH\b|青海"), "Site"),
    (re.compile(r"\bSLA-\d{4}-\d{3}\b"), "Contract"),
    (re.compile(r"\bQH2023\b|0\.1796"), "CarbonFactor"),
    (re.compile(r"\bP80\b"), "Metric"),
    (re.compile(r"\b(?:DOC|TAB|IMG)-[A-Z]+-\d{3}\b"), "Asset"),
]

_TYPE_TO_ID = {
    "Task": {"T001": "Task:T001"},
    "Model": {
        "demo_model": "Model:demo_model",
        "qwen2.5-72b": "Model:qwen2.5-72b",
        "deepseek-r1-32b": "Model:deepseek-r1-32b",
        "pangu_alpha": "Model:pangu_alpha",
    },
    "Device": {"ASCEND_910B": "Device:ASCEND_910B", "910B": "Device:ASCEND_910B"},
    "Site": {"SITE-QH": "Site:SITE-QH", "青海": "Site:SITE-QH"},
    "Contract": {"SLA-2026-001": "Contract:SLA-2026-001"},
    "CarbonFactor": {"QH2023": "CarbonFactor:QH2023", "0.1796": "CarbonFactor:QH2023"},
    "Metric": {"P80": "Metric:P80"},
    "Asset": {
        "DOC-WO-001": "Asset:DOC-WO-001",
        "DOC-DEV-001": "Asset:DOC-DEV-001",
        "DOC-SLA-001": "Asset:DOC-SLA-001",
        "DOC-CARBON-001": "Asset:DOC-CARBON-001",
        "TAB-BENCH-001": "Asset:TAB-BENCH-001",
        "TAB-GRID-001": "Asset:TAB-GRID-001",
        "IMG-RACK-001": "Asset:IMG-RACK-001",
        "IMG-CURVE-001": "Asset:IMG-CURVE-001",
    },
}


def extract_entity_mentions(text: str) -> List[Dict[str, str]]:
    """规则抽取实体提及；返回实体 ID、类型与命中片段。"""
    found: Dict[str, Dict[str, str]] = {}
    for pattern, entity_type in _PATTERNS:
        for match in pattern.finditer(text or ""):
            raw = match.group(0)
            entity_id = _TYPE_TO_ID.get(entity_type, {}).get(raw)
            if entity_id:
                found[entity_id] = {
                    "entity_id": entity_id,
                    "type": entity_type,
                    "mention": raw,
                }
    return sorted(found.values(), key=lambda item: item["entity_id"])


_PAIR_RELATIONS = {
    ("Task", "Model"): "uses_model",
    ("Task", "Device"): "requires_device",
    ("Task", "Contract"): "governed_by",
    ("Task", "Metric"): "has_metric",
    ("Device", "Site"): "runs_on",
    ("Site", "CarbonFactor"): "grid_factor",
    ("CarbonFactor", "Policy"): "defined_by",
    ("Contract", "Policy"): "references",
    ("Asset", "Task"): "described_by",
}


def candidate_triples(text: str) -> List[Dict[str, str]]:
    """半自动抽取候选三元组，供人工确认后写入图谱。"""
    mentions = extract_entity_mentions(text)
    triples = []
    for i, left in enumerate(mentions):
        for right in mentions[i + 1:]:
            pair = (left["type"], right["type"])
            relation = _PAIR_RELATIONS.get(pair)
            reverse = False
            if relation is None:
                relation = _PAIR_RELATIONS.get((right["type"], left["type"]))
                reverse = relation is not None
            if relation is None:
                continue
            source, target = (right, left) if reverse else (left, right)
            triples.append({
                "source": source["entity_id"],
                "relation": relation,
                "target": target["entity_id"],
                "evidence": f"{source['mention']} … {target['mention']}",
                "status": "candidate",
            })
    # 去重
    unique = {f"{t['source']}|{t['relation']}|{t['target']}": t for t in triples}
    return list(unique.values())
