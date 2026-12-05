"""数据接入层契约（provider contract）。

本包定义真实监控 / 公开数据源接入时必须实现的公共接口与可信度分级，
主链路当前使用模拟实现（business.build_demo_energy / query_resources），
但碳排放积分已经复用这里的覆盖性校验（coverage_issues），
因此接入真实时序数据时不需要改业务层的积分逻辑。

接入顺序建议：
1. 实现 ResourceProvider，返回带 observed_at 的实时快照；
2. 实现 EnergyProvider，返回无缺口、无重叠的 Segment 序列；
3. 在 business 中替换 query_resources / build_demo_energy 的调用点；
4. 保持 Provenance 的 source_kind 不变，避免把 estimated 混称为 measured。
"""
from providers.base import (  # noqa: F401
    SOURCE_KINDS,
    CoverageIssue,
    EnergyProvider,
    Provenance,
    ProviderUnavailable,
    ResourceProvider,
    Segment,
    coverage_issues,
    ensure_aware,
)

__all__ = [
    "SOURCE_KINDS",
    "CoverageIssue",
    "EnergyProvider",
    "Provenance",
    "ProviderUnavailable",
    "ResourceProvider",
    "Segment",
    "coverage_issues",
    "ensure_aware",
]
