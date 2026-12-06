"""多模态数据资产目录与检索-推理。

- 资产清单来自 assets/manifest.json，逐文件校验 SHA-256；
- 文本/表格/图像统一转成可检索的 chunk：文本按段落、表格按行、图像按描述；
- BM25（纯 Python）返回带 asset_id/chunk_id 的引用，供智能体与页面复核；
- answer_with_citations 用规则合成答案 + 图谱路径，不调用大模型，避免编造。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import knowledge_graph as kg

ROOT = Path(__file__).resolve().parent
ASSET_ROOT = ROOT / "assets"
MANIFEST_PATH = ASSET_ROOT / "manifest.json"
CHUNK_SIZE = 420
TOP_K = 5
BM25_K1 = 1.5
BM25_B = 0.75

try:
    import jieba

    jieba.setLogLevel(20)
except Exception:  # pragma: no cover - jieba 缺失时退化为正则
    jieba = None

_STOPWORDS = {
    "的", "了", "和", "与", "及", "或", "是", "在", "对", "为", "从", "到", "按",
    "一个", "这个", "那个", "以及", "可以", "需要", "进行", "任务", "系统",
    "the", "and", "for", "with", "that", "this", "from", "are", "is",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> Dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"资产清单不存在: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def catalog() -> List[Dict[str, Any]]:
    data = load_manifest()
    items = []
    for asset in data.get("assets", []):
        path = ROOT / asset["path"]
        exists = path.is_file()
        actual = _sha256(path) if exists else ""
        items.append({
            **asset,
            "exists": exists,
            "actual_sha256": actual,
            "hash_ok": bool(exists and actual == asset.get("sha256")),
            "absolute_path": str(path),
        })
    return items


def catalog_stats() -> Dict[str, Any]:
    items = catalog()
    modalities = Counter(item["modality"] for item in items)
    return {
        "total": len(items),
        "modalities": dict(modalities),
        "hash_ok": sum(1 for item in items if item["hash_ok"]),
        "hash_bad": [item["asset_id"] for item in items if not item["hash_ok"]],
        "graph": kg.stats(),
    }


def get_asset(asset_id: str) -> Optional[Dict[str, Any]]:
    for item in catalog():
        if item["asset_id"] == asset_id:
            return item
    return None


def preview(asset_id: str) -> Dict[str, Any]:
    item = get_asset(asset_id)
    if item is None:
        return {"status": "not_found", "asset_id": asset_id}
    path = Path(item["absolute_path"])
    if not path.is_file():
        return {"status": "missing", "asset": item}
    if item["modality"] == "image":
        return {"status": "ok", "asset": item, "kind": "image", "path": str(path)}
    if item["modality"] == "table":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return {"status": "ok", "asset": item, "kind": "table", "rows": rows}
    return {
        "status": "ok",
        "asset": item,
        "kind": "text",
        "text": path.read_text(encoding="utf-8"),
    }


def _tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    words = []
    if jieba is not None:
        words.extend(jieba.lcut(text))
    else:
        words.extend(re.findall(r"[\w\.\-]+|[\u4e00-\u9fff]", text))
    # 中文二元组，弥补分词在专有名词上的切分差异
    chinese = re.findall(r"[\u4e00-\u9fff]+", text)
    for block in chinese:
        if len(block) >= 2:
            words.extend(block[i:i + 2] for i in range(len(block) - 1))
    cleaned = []
    for word in words:
        token = word.strip().lower()
        if not token or token in _STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        cleaned.append(token)
    return cleaned


def _chunk_text(text: str, asset: Dict[str, Any]) -> List[Dict[str, Any]]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    chunks = []
    buffer = ""
    for block in blocks:
        if len(buffer) + len(block) + 2 <= CHUNK_SIZE:
            buffer = f"{buffer}\n\n{block}".strip()
        else:
            if buffer:
                chunks.append(buffer)
            buffer = block[:CHUNK_SIZE]
    if buffer:
        chunks.append(buffer)
    return [
        {
            "chunk_id": index,
            "text": f"《{asset['title']}》\n{chunk}",
            "raw_text": chunk,
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


def _chunk_table(rows: List[Dict[str, str]], asset: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunks = []
    group = []
    for row in rows:
        parts = [f"{key}={value}" for key, value in row.items() if value not in (None, "")]
        group.append("；".join(parts))
        if len(group) >= 8:
            chunks.append("\n".join(group))
            group = []
    if group:
        chunks.append("\n".join(group))
    return [
        {
            "chunk_id": index,
            "text": f"《{asset['title']}》表格\n{chunk}",
            "raw_text": chunk,
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


def _chunk_image(asset: Dict[str, Any]) -> List[Dict[str, Any]]:
    keywords = "、".join(asset.get("keywords", []))
    entities = "、".join(asset.get("entities", []))
    text = (
        f"《{asset['title']}》图像资产。"
        f"描述：{asset.get('description', '')}。"
        f"关键词：{keywords}。实体：{entities}。"
        f"图像路径：{asset['path']}。"
    )
    return [{"chunk_id": 1, "text": text, "raw_text": asset.get("description", "")}]


_CORPUS: Optional[List[Dict[str, Any]]] = None


def _build_corpus() -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    for asset in catalog():
        if not asset["hash_ok"]:
            continue
        if asset["modality"] == "text":
            text = Path(asset["absolute_path"]).read_text(encoding="utf-8")
            raw_chunks = _chunk_text(text, asset)
        elif asset["modality"] == "table":
            with Path(asset["absolute_path"]).open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            raw_chunks = _chunk_table(rows, asset)
        else:
            raw_chunks = _chunk_image(asset)
        for chunk in raw_chunks:
            chunk.update({
                "asset_id": asset["asset_id"],
                "title": asset["title"],
                "modality": asset["modality"],
                "path": asset["path"],
                "source_type": asset["source_type"],
                "trust_level": asset["trust_level"],
                "citation": f"{asset['asset_id']}#{chunk['chunk_id']}",
            })
            chunk["tokens"] = _tokenize(chunk["text"])
            chunks.append(chunk)
    return chunks


def corpus() -> List[Dict[str, Any]]:
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = _build_corpus()
    return _CORPUS


def _bm25_scores(query: str, chunks: List[Dict[str, Any]]) -> List[float]:
    query_tokens = _tokenize(query)
    if not query_tokens or not chunks:
        return [0.0] * len(chunks)
    doc_tokens = [chunk["tokens"] for chunk in chunks]
    doc_len = [len(tokens) for tokens in doc_tokens]
    avg_len = sum(doc_len) / len(doc_len) if doc_len else 0.0
    df = Counter()
    for tokens in doc_tokens:
        for token in set(tokens):
            df[token] += 1
    n_docs = len(chunks)
    idf = {
        token: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
        for token, freq in df.items()
    }
    scores = []
    for tokens, length in zip(doc_tokens, doc_len):
        tf = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            if token not in tf:
                continue
            numerator = tf[token] * (BM25_K1 + 1)
            denominator = tf[token] + BM25_K1 * (1 - BM25_B + BM25_B * length / (avg_len or 1))
            score += idf.get(token, 0.0) * numerator / denominator
        scores.append(score)
    return scores


def search_assets(query: str, top_k: int = TOP_K) -> Dict[str, Any]:
    query = (query or "").strip()
    if not query:
        return {"status": "empty_query", "query": query, "results": []}
    chunks = corpus()
    scores = _bm25_scores(query, chunks)
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    results = []
    for score, chunk in ranked:
        if score <= 0:
            continue
        results.append({
            "asset_id": chunk["asset_id"],
            "title": chunk["title"],
            "modality": chunk["modality"],
            "path": chunk["path"],
            "source_type": chunk["source_type"],
            "trust_level": chunk["trust_level"],
            "chunk_id": chunk["chunk_id"],
            "citation": chunk["citation"],
            "score": round(score, 4),
            "text": chunk["raw_text"],
        })
        if len(results) >= top_k:
            break
    return {
        "status": "ok" if results else "no_match",
        "query": query,
        "results": results,
        "citations": [item["citation"] for item in results],
        "corpus_chunks": len(chunks),
    }


def _intent(query: str) -> str:
    text = (query or "").lower()
    if any(word in text for word in ("sla", "违约", "超期", "截止", "协商", "合同")):
        return "sla"
    if any(word in text for word in ("碳", "因子", "0.1796", "绿电", "排放")):
        return "carbon"
    if any(word in text for word in ("功率", "910b", "设备", "卡", "节点")):
        return "device"
    if any(word in text for word in ("p80", "耗时", "样本", "基准", "证据")):
        return "benchmark"
    return "general"


def _path_text(path: List[str]) -> str:
    if not path:
        return ""
    return " → ".join(path)


def answer_with_citations(query: str, top_k: int = TOP_K) -> Dict[str, Any]:
    search = search_assets(query, top_k=top_k)
    intent = _intent(query)
    citations = search["results"]
    first = citations[0]["citation"] if citations else ""

    def with_citation(text: str) -> str:
        return f"{text} [{first}]" if first else text

    path: List[str] = []
    if intent == "sla":
        path = kg.find_path("Task:T001", "Contract:SLA-2026-001")
        answer = with_citation(
            "根据 SLA-2026-001：任务 T001 必须在 8 小时内完成，最长等待 6 小时；"
            "超期触发人工协商，系统不得自动修改任务参数或伪造完成记录。"
        )
    elif intent == "carbon":
        path = kg.find_path("Task:T001", "CarbonFactor:QH2023")
        answer = with_citation(
            "青海 2023 年电力平均碳因子为 0.1796 kgCO2/kWh；这是官方年均值，"
            "日内曲线是 derived 假设（范围约 0.085–0.263），不能当作官方小时数据。"
        )
    elif intent == "device":
        path = kg.find_path("Task:T001", "Device:ASCEND_910B")
        answer = with_citation(
            "T001 申请 8 张昇腾 910B（示例八卡节点）；2.0 kW 是任务总平均功率假设，"
            "不是单卡 TDP；资源快照是模拟的，不代表真实集群监控。"
        )
    elif intent == "benchmark":
        path = kg.find_path("Task:T001", "Metric:P80")
        answer = with_citation(
            "demo_model / 8 卡 / 10000 items 的 P80 为 82 分钟（20 条 synthetic）；"
            "lora_finetune / pangu_alpha / 8 卡 / 10000 items 没有成功样本，"
            "必须返回 insufficient_data，不能跨配置外推。"
        )
    else:
        path = kg.find_path("Task:T001", "Contract:SLA-2026-001")
        if citations:
            answer = "检索到以下证据，按相关度排序：" + "；".join(
                f"{item['citation']} {item['text'][:80]}" for item in citations[:3]
            )
        else:
            answer = "现有资产没有检索到足够证据；系统不编造答案。"

    return {
        "status": "ok" if citations else "no_match",
        "query": query,
        "intent": intent,
        "answer": answer,
        "citations": citations,
        "reasoning_path": path,
        "path_text": _path_text(path),
        "note": "规则合成 + BM25 检索 + 图谱路径；不调用大模型，引用可在资产目录复核。",
    }


def rebuild_corpus() -> None:
    """测试或资产更新后强制重建。"""
    global _CORPUS
    _CORPUS = None
