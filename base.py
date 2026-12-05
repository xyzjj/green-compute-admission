"""数据接入层公共契约：可信度分级、时区归一、覆盖性校验。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Protocol

try:
    from zoneinfo import ZoneInfo

    LOCAL_TZ = ZoneInfo("Asia/Shanghai")
except Exception:  # 极端环境无 tzdata
    LOCAL_TZ = timezone(timedelta(hours=8))

# 数据可信度分级：由强到弱
SOURCE_KINDS = ("measured", "published", "derived", "synthetic")

# 段与段之间允许的容差，用于吸收 CSV 秒级误差
GAP_TOLERANCE = timedelta(seconds=1)

class ProviderUnavailable(RuntimeError):
    """显式配置了数据源但不可用。此异常不允许被静默降级吞掉。"""

def ensure_aware(dt: datetime | None, tz=LOCAL_TZ) -> datetime:
    """统一时区：naive 时间按本地时区补齐，aware 时间转换到本地时区。

    业务层可能传 datetime.now()（naive），CSV 里是 +08:00。
    不归一化会在比较时抛 TypeError，这是接入真实数据最常见的坑。
    """
    if dt is None:
        return datetime.now(tz)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)

def fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")

@dataclass(frozen=True)
class Provenance:
    """数据出处。每一个数字都必须能回答：谁给的、什么时候、什么级别。"""

    source_id: str
    source_kind: str
    fetched_at: str
    reference: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.source_kind not in SOURCE_KINDS:
            raise ValueError(
                f"source_kind 必须属于 {SOURCE_KINDS}，收到 {self.source_kind!r}"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_kind": self.source_kind,
            "fetched_at": self.fetched_at,
            "reference": self.reference,
            "note": self.note,
        }

@dataclass(frozen=True)
class Segment:
    start: datetime
    end: datetime
    intensity: float

@dataclass(frozen=True)
class CoverageIssue:
    kind: str  # "gap" | "overlap" | "empty"
    start: datetime | None
    end: datetime | None
    message: str

def coverage_issues(
    segments: Iterable[Segment],
    start: datetime,
    end: datetime,
    tolerance: timedelta = GAP_TOLERANCE,
) -> list[CoverageIssue]:
    """校验 [start, end] 是否被无缺口、无重叠地覆盖。

    真实数据一定会在这里翻车——而它翻车，正是系统该拒绝出数的时候。
    """
    if end <= start:
        return [CoverageIssue("empty", start, end, "查询区间非法：结束时间早于开始时间")]

    ordered = sorted(
        (s for s in segments if s.end > start and s.start < end),
        key=lambda s: s.start,
    )

    if not ordered:
        return [
            CoverageIssue(
                "empty", start, end,
                f"{fmt(start)} – {fmt(end)} 无任何碳强度数据",
            )
        ]

    issues: list[CoverageIssue] = []
    cursor = start

    for seg in ordered:
        seg_start = max(seg.start, start)
        seg_end = min(seg.end, end)

        if seg_start > cursor + tolerance:
            issues.append(
                CoverageIssue(
                    "gap", cursor, seg_start,
                    f"{fmt(cursor)} – {fmt(seg_start)} 存在数据缺口",
                )
            )
        elif seg_start < cursor - tolerance:
            overlap_end = min(cursor, seg_end)
            issues.append(
                CoverageIssue(
                    "overlap", seg_start, overlap_end,
                    f"{fmt(seg_start)} – {fmt(overlap_end)} 区间重叠",
                )
            )

        cursor = max(cursor, seg_end)

    if cursor < end - tolerance:
        issues.append(
            CoverageIssue(
                "gap", cursor, end,
                f"{fmt(cursor)} – {fmt(end)} 存在数据缺口",
            )
        )

    return issues

def invalid_energy(
    issues: list[CoverageIssue] | list[str],
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    messages = [
        i.message if isinstance(i, CoverageIssue) else str(i) for i in issues
    ]
    return {
        "valid": False,
        "segments": [],
        "issues": messages,
        "provenance": provenance or {},
    }

class ResourceProvider(Protocol):
    def query(self, now: datetime | None = None) -> dict[str, Any]: ...

class EnergyProvider(Protocol):
    def curve(self, start: datetime, end: datetime) -> dict[str, Any]: ...