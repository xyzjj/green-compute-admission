"""
history_store.py
双库存储层：基准样本库（history）+ 闭环反馈库（execution_feedbacks）。

设计要点：
- 每次写入都带上 provenance（来源、可信度、核验状态、内容指纹），
  让“这个数字从哪来”在 SQL 层就能回答，而不是只写在文档里；
- 基准样本用命名空间（namespace）分配稳定主键，多组演示数据不会互相覆盖；
- 同一条评估单只接受一次反馈，防止重复回填把偏差均值“刷”到校准门槛；
- 旧库通过增量迁移补齐字段，用户不需要删库重建。
"""
import csv
import hashlib
import io
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

DB_PATH = (
    Path(__file__).resolve().parent
    / "records"
    / "history.sqlite3"
)

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_IMPORT_ROWS = 10000

# 对外 CSV 契约：只暴露 10 个业务字段，provenance 由系统自动补齐。
CSV_FIELDS = [
    "record_id",
    "task_type",
    "model_name",
    "workload_size",
    "workload_unit",
    "device_type",
    "device_count",
    "duration_minutes",
    "status",
    "data_source",
]

# 基准库完整列（含 provenance）
HISTORY_COLUMNS = CSV_FIELDS + [
    "imported_at",
    "source_type",
    "source_reference",
    "trust_level",
    "verification_status",
    "ingested_at",
    "observed_at",
    "trace_id",
    "content_hash",
    "quality_flags",
]

# 闭环反馈库完整列
FEEDBACK_COLUMNS = [
    "feedback_id",
    "evaluation_id",
    "task_type",
    "model_name",
    "device_type",
    "device_count",
    "actual_duration_min",
    "estimated_duration_min",
    "duration_deviation_pct",
    "actual_power_kw",
    "status",
    "deadline_missed",
    "created_at",
    "source_type",
    "trust_level",
    "verification_status",
    "trace_id",
    "workload_size",
    "raw_p80_minutes",
    "calibrated_duration_minutes",
    "calibration_factor",
    "actual_start",
    "sla_basis",
]

# 旧库平滑升级：history 表在 10 个业务列之外补齐 provenance 列
HISTORY_MIGRATIONS = [
    ("source_type", "TEXT"),
    ("source_reference", "TEXT"),
    ("trust_level", "TEXT"),
    ("verification_status", "TEXT"),
    ("ingested_at", "TEXT"),
    ("observed_at", "TEXT"),
    ("trace_id", "TEXT"),
    ("content_hash", "TEXT"),
    ("quality_flags", "TEXT"),
]

# 旧库平滑升级所需的闭环字段
FEEDBACK_MIGRATIONS = [
    ("workload_size", "INTEGER"),
    ("raw_p80_minutes", "REAL"),
    ("calibrated_duration_minutes", "REAL"),
    ("calibration_factor", "REAL"),
    ("actual_start", "TEXT"),
    ("sla_basis", "TEXT"),
    ("source_type", "TEXT"),
    ("trust_level", "TEXT"),
    ("verification_status", "TEXT"),
    ("trace_id", "TEXT"),
]

HISTORY_INSERT_SQL = f"""
INSERT INTO history ({", ".join(HISTORY_COLUMNS)})
VALUES ({", ".join("?" for _ in HISTORY_COLUMNS)})
"""

FEEDBACK_INSERT_SQL = f"""
INSERT INTO execution_feedbacks ({", ".join(FEEDBACK_COLUMNS)})
VALUES ({", ".join("?" for _ in FEEDBACK_COLUMNS)})
"""

FEEDBACK_STATUSES = {"success", "failed", "cancelled", "timeout"}


def _table_columns(conn, table: str) -> set:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}


def _ensure_columns(conn, table: str, migrations) -> None:
    """为已存在的旧表补齐新字段，避免用户删库重建。"""
    existing = _table_columns(conn, table)
    for name, decl in migrations:
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


def _ensure_feedback_columns(conn) -> None:
    _ensure_columns(conn, "execution_feedbacks", FEEDBACK_MIGRATIONS)


def connect_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 先显式创建空文件再交给 sqlite：某些受限环境（只读重定向 / 特殊 ACL）
    # 下 sqlite 自行创建文件会失败，而先 touch 再打开可以给出更清晰的错误。
    if not DB_PATH.exists():
        DB_PATH.touch(exist_ok=True)

    conn = sqlite3.connect(
        str(DB_PATH),
        timeout=15,
    )
    conn.row_factory = sqlite3.Row

    return conn


def init_db():
    conn = connect_db()

    try:
        with conn:
            # 1. 历史基准数据表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    record_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    workload_size INTEGER NOT NULL
                        CHECK (workload_size > 0),
                    workload_unit TEXT NOT NULL,
                    device_type TEXT NOT NULL,
                    device_count INTEGER NOT NULL
                        CHECK (device_count > 0),
                    duration_minutes REAL NOT NULL
                        CHECK (duration_minutes > 0),
                    status TEXT NOT NULL
                        CHECK (
                            status IN (
                                'success',
                                'failed',
                                'cancelled'
                            )
                        ),
                    data_source TEXT NOT NULL
                        CHECK (
                            data_source IN (
                                'synthetic',
                                'measured'
                            )
                        ),
                    imported_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,
                    source_type TEXT,
                    source_reference TEXT,
                    trust_level TEXT,
                    verification_status TEXT,
                    ingested_at TEXT,
                    observed_at TEXT,
                    trace_id TEXT,
                    content_hash TEXT,
                    quality_flags TEXT
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_history_match
                ON history (
                    task_type,
                    model_name,
                    workload_size,
                    device_count,
                    device_type,
                    data_source,
                    status
                )
            """)

            # 2. 事后执行反馈与偏差追踪表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS execution_feedbacks (
                    feedback_id TEXT PRIMARY KEY,
                    evaluation_id TEXT,
                    task_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    device_type TEXT NOT NULL,
                    device_count INTEGER NOT NULL,
                    actual_duration_min REAL NOT NULL,
                    estimated_duration_min REAL,
                    duration_deviation_pct REAL,
                    actual_power_kw REAL,
                    status TEXT NOT NULL,
                    deadline_missed INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    source_type TEXT,
                    trust_level TEXT,
                    verification_status TEXT,
                    trace_id TEXT,
                    workload_size INTEGER,
                    raw_p80_minutes REAL,
                    calibrated_duration_minutes REAL,
                    calibration_factor REAL,
                    actual_start TEXT,
                    sla_basis TEXT
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_fb_eval_id
                ON execution_feedbacks (evaluation_id)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_fb_model
                ON execution_feedbacks (model_name)
            """)

            _ensure_columns(conn, "history", HISTORY_MIGRATIONS)
            _ensure_feedback_columns(conn)

            # 同一评估单只允许一条反馈，从库层面阻断重复回填。
            # 旧库若已有重复数据，跳过建索引但不影响业务层的显式去重。
            try:
                conn.execute("""
                    CREATE UNIQUE INDEX IF NOT EXISTS
                    idx_fb_eval_unique
                    ON execution_feedbacks (evaluation_id)
                    WHERE evaluation_id IS NOT NULL
                """)
            except sqlite3.IntegrityError:
                pass

    finally:
        conn.close()


def _canonical_hash(values: Dict[str, Any]) -> str:
    encoded = json.dumps(
        values,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def insert_history_row(
    conn,
    row: Dict[str, Any],
    *,
    source_type: str,
    source_reference: Optional[str],
    trust_level: str,
    verification_status: str,
    trace_id: Optional[str] = None,
    observed_at: Optional[str] = None,
    quality_flags: Optional[List[str]] = None,
) -> None:
    """统一写入基准库，自动补齐 provenance 与内容指纹。"""
    payload = {field: row[field] for field in CSV_FIELDS}
    now = datetime.now(timezone.utc).isoformat()
    values = (
        row["record_id"],
        row["task_type"],
        row["model_name"],
        int(row["workload_size"]),
        row["workload_unit"],
        row["device_type"],
        int(row["device_count"]),
        float(row["duration_minutes"]),
        row["status"],
        row["data_source"],
        now,
        source_type,
        source_reference,
        trust_level,
        verification_status,
        now,
        observed_at,
        trace_id or row["record_id"],
        _canonical_hash(payload),
        json.dumps(quality_flags or [], ensure_ascii=False),
    )
    conn.execute(HISTORY_INSERT_SQL, values)


def required_text(row, field):
    value = row.get(field)

    if not isinstance(value, str):
        raise ValueError(f"{field} 必须是字符串。")

    value = value.strip()

    if not value:
        raise ValueError(f"{field} 不能为空。")

    if len(value) > 200:
        raise ValueError(f"{field} 长度不能超过 200。")

    return value


def positive_integer(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} 必须是正整数。")

    text = str(value).strip()

    if not text.isascii() or not text.isdigit():
        raise ValueError(f"{field} 必须是正整数。")

    number = int(text)

    # 避免超出 SQLite 有符号整数范围。
    if not 0 < number <= 9223372036854775807:
        raise ValueError(f"{field} 超出允许范围。")

    return number


def normalize_row(row):
    result = {
        field: required_text(row, field)
        for field in [
            "record_id",
            "task_type",
            "model_name",
            "workload_unit",
            "device_type",
            "status",
            "data_source",
        ]
    }

    if result["record_id"].startswith("builtin-"):
        raise ValueError(
            "record_id 的 builtin- 前缀为内置历史保留。"
        )

    result["workload_size"] = positive_integer(
        row.get("workload_size"),
        "workload_size",
    )

    result["device_count"] = positive_integer(
        row.get("device_count"),
        "device_count",
    )

    try:
        duration = float(row.get("duration_minutes"))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "duration_minutes 必须是有效数值。"
        ) from error

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(
            "duration_minutes 必须是大于 0 的有限数值。"
        )

    result["duration_minutes"] = duration

    if result["workload_unit"] != "items":
        raise ValueError(
            "当前版本只支持 workload_unit=items。"
        )

    if result["status"] not in {
        "success",
        "failed",
        "cancelled",
    }:
        raise ValueError(
            "status 必须是 success、failed 或 cancelled。"
        )

    if result["data_source"] not in {
        "synthetic",
        "measured",
    }:
        raise ValueError(
            "data_source 必须是 synthetic 或 measured。"
        )

    # device_type 描述的是设备规格标签（本项目统一为 SIMULATED_NPU），
    # 数据来源由 data_source / trust_level 表达，两者不再交叉互斥：
    # 旧实现禁止 measured + SIMULATED_NPU，导致实测回写与 CSV 导入规则冲突。
    return result


def row_values(row):
    return tuple(row[field] for field in CSV_FIELDS)


def seed_demo_history(demo_history, namespace: str = "builtin-demo-v1"):
    """
    稳定编号 + 幂等插入。

    namespace 决定主键前缀：不同演示数据集（内置标杆 / 阶梯基准）使用不同命名空间，
    否则第二组数据会因主键冲突被 INSERT OR IGNORE 静默丢弃。
    """
    init_db()

    conn = connect_db()

    try:
        with conn:
            for index, row in enumerate(demo_history, start=1):
                values = dict(row)
                values["record_id"] = f"{namespace}-{index:03d}"
                values.setdefault("workload_unit", "items")
                values.setdefault("device_type", "SIMULATED_NPU")
                conn.execute(
                    HISTORY_INSERT_SQL.replace(
                        "INSERT INTO",
                        "INSERT OR IGNORE INTO",
                        1,
                    ),
                    (
                        values["record_id"],
                        values["task_type"],
                        values["model_name"],
                        int(values["workload_size"]),
                        values["workload_unit"],
                        values["device_type"],
                        int(values["device_count"]),
                        float(values["duration_minutes"]),
                        values["status"],
                        values["data_source"],
                        datetime.now(timezone.utc).isoformat(),
                        "builtin_demo",
                        namespace,
                        "synthetic",
                        "not_applicable",
                        datetime.now(timezone.utc).isoformat(),
                        None,
                        values["record_id"],
                        _canonical_hash({field: values[field] for field in CSV_FIELDS}),
                        json.dumps([], ensure_ascii=False),
                    ),
                )
    finally:
        conn.close()

    return namespace


def import_history_csv(raw_bytes):
    """
    整批校验、整批提交。

    同 ID、同内容：跳过。
    同 ID、不同内容：报错并回滚整个文件。
    """
    if not isinstance(raw_bytes, bytes):
        raise ValueError("请提供 CSV 文件字节内容。")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV 文件不能超过 2 MiB。")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(
            "CSV 必须使用 UTF-8 编码。"
        ) from error

    reader = csv.DictReader(io.StringIO(text))

    headers = reader.fieldnames or []

    if (
        len(headers) != len(CSV_FIELDS)
        or set(headers) != set(CSV_FIELDS)
    ):
        raise ValueError(
            "CSV 表头不正确，请使用页面提供的模板。"
        )

    records = []
    seen_ids = set()

    for index, row in enumerate(reader, start=2):
        if len(records) >= MAX_IMPORT_ROWS:
            raise ValueError(
                f"单次最多导入 {MAX_IMPORT_ROWS} 条记录。"
            )

        if None in row or any(
            value is None for value in row.values()
        ):
            raise ValueError(
                f"CSV 第 {index} 行列数与表头不一致。"
            )

        try:
            normalized = normalize_row(row)
        except ValueError as error:
            raise ValueError(
                f"CSV 第 {index} 行：{error}"
            ) from error

        record_id = normalized["record_id"]

        if record_id in seen_ids:
            raise ValueError(
                f"CSV 第 {index} 行：文件内 record_id 重复。"
            )

        seen_ids.add(record_id)
        records.append(normalized)

    if not records:
        raise ValueError("CSV 没有数据记录。")

    init_db()

    conn = connect_db()

    inserted = 0
    skipped = 0
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        with conn:
            for row in records:
                existing = conn.execute(
                    """
                    SELECT *
                    FROM history
                    WHERE record_id = ?
                    """,
                    (row["record_id"],),
                ).fetchone()

                if existing is not None:
                    if row_values(existing) != row_values(row):
                        raise ValueError(
                            f'记录 {row["record_id"]} 已存在，'
                            "但内容不同；整个文件未提交。"
                        )

                    skipped += 1
                    continue

                insert_history_row(
                    conn,
                    row,
                    source_type="csv_import",
                    source_reference=f"sha256:{file_sha256}",
                    trust_level="measured_unverified" if row["data_source"] == "measured" else "synthetic",
                    verification_status="unverified",
                    trace_id=f"csv:{row['record_id']}",
                )
                inserted += 1

    finally:
        conn.close()

    return {
        "inserted": inserted,
        "skipped": skipped,
        "total": len(records),
        "file_sha256": file_sha256,
    }


def query_success_history(
    task_type,
    model_name,
    workload_size,
    device_count,
    device_type="SIMULATED_NPU",
    data_source="synthetic",
):
    init_db()

    conn = connect_db()

    try:
        rows = conn.execute(
            """
            SELECT *
            FROM history
            WHERE task_type = ?
              AND model_name = ?
              AND workload_size = ?
              AND workload_unit = 'items'
              AND device_count = ?
              AND device_type = ?
              AND data_source = ?
              AND status = 'success'
            ORDER BY record_id
            """,
            (
                task_type,
                model_name,
                workload_size,
                device_count,
                device_type,
                data_source,
            ),
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def history_summary():
    init_db()

    conn = connect_db()

    try:
        rows = conn.execute("""
            SELECT
                task_type,
                model_name,
                workload_size,
                workload_unit,
                device_type,
                device_count,
                data_source,
                COUNT(*) AS total_count,
                SUM(
                    CASE WHEN status = 'success'
                    THEN 1 ELSE 0 END
                ) AS success_count,
                SUM(
                    CASE WHEN status = 'failed'
                    THEN 1 ELSE 0 END
                ) AS failed_count,
                SUM(
                    CASE WHEN status = 'cancelled'
                    THEN 1 ELSE 0 END
                ) AS cancelled_count
            FROM history
            GROUP BY
                task_type,
                model_name,
                workload_size,
                workload_unit,
                device_type,
                device_count,
                data_source
            ORDER BY
                data_source,
                task_type,
                model_name,
                workload_size,
                device_count
        """).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def evidence_snapshot(rows):
    """为评估结果保存可复核的证据指纹。"""
    canonical = [
        {field: row[field] for field in CSV_FIELDS}
        for row in sorted(
            rows,
            key=lambda row: row["record_id"],
        )
    ]

    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    digest = hashlib.sha256(encoded).hexdigest()

    return {
        "data_version": f"history-sha256:{digest}",
        "evidence_sha256": digest,
        "history_record_ids": [
            row["record_id"] for row in canonical
        ],
        "queried_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }


def template_csv():
    output = io.StringIO()

    writer = csv.DictWriter(
        output,
        fieldnames=CSV_FIELDS,
    )
    writer.writeheader()

    writer.writerow({
        "record_id": "example-run-001",
        "task_type": "batch_inference",
        "model_name": "demo_model",
        "workload_size": 20000,
        "workload_unit": "items",
        "device_type": "SIMULATED_NPU",
        "device_count": 8,
        "duration_minutes": 120,
        "status": "success",
        "data_source": "synthetic",
    })

    return output.getvalue().encode("utf-8-sig")


# ============================================================
# 执行反馈回写与预测偏差统计接口
# ============================================================

def _parse_instant(value):
    """把 ISO 字符串解析为带时区的 datetime；非法或空值返回 None。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _judge_sla(
    *,
    actual_duration_min,
    deadline_hours,
    evaluated_at,
    planned_start,
    actual_start,
):
    """
    SLA 判定：完成时刻 = 启动时刻 + 实测耗时，与“评估时刻 + 截止小时数”比较。

    启动时刻优先取用户回填的 actual_start，其次取推荐窗口 start；都没有时
    退回“耗时 vs 截止窗口”的旧口径，并记录 sla_basis 便于审计。
    """
    if not deadline_hours or deadline_hours <= 0:
        return 0, "unknown_no_deadline", None

    base = _parse_instant(evaluated_at)
    if base is None:
        return int(actual_duration_min > deadline_hours * 60), "legacy_duration_only", None

    deadline_at = base + timedelta(hours=deadline_hours)
    start = None
    sla_basis = "unknown"
    for candidate, label in (
        (actual_start, "reported_actual_start"),
        (planned_start, "recommended_start"),
        (evaluated_at, "evaluated_at_immediate"),
    ):
        start = _parse_instant(candidate)
        if start is not None:
            sla_basis = label
            break

    if start is None:
        return 0, "unknown_no_start", deadline_at.isoformat()

    finish = start + timedelta(minutes=actual_duration_min)
    return int(finish > deadline_at), sla_basis, deadline_at.isoformat()


def get_feedback_by_evaluation(evaluation_id: str) -> Optional[Dict[str, Any]]:
    if not evaluation_id:
        return None

    init_db()
    conn = connect_db()

    try:
        row = conn.execute(
            "SELECT * FROM execution_feedbacks WHERE evaluation_id = ?",
            (evaluation_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def record_execution_feedback(
    *,
    evaluation_id: Optional[str] = None,
    task_type: str,
    model_name: str,
    device_type: str = "SIMULATED_NPU",
    device_count: int,
    actual_duration_min: float,
    estimated_duration_min: Optional[float] = None,
    raw_p80_minutes: Optional[float] = None,
    calibrated_duration_minutes: Optional[float] = None,
    calibration_factor: Optional[float] = None,
    actual_power_kw: Optional[float] = None,
    deadline_hours: Optional[float] = None,
    status: str = "success",
    workload_size: Optional[int] = None,
    actual_start: Optional[str] = None,
    evaluated_at: Optional[str] = None,
    planned_start: Optional[str] = None,
) -> Dict[str, Any]:
    """
    记录实际执行指标，计算相对原始 P80 的偏差与 SLA 判定，
    并把成功的实测样本回写基准库，让分位数随真实运行滚动更新。

    幂等约束：同一 evaluation_id 只接受一次反馈；重复提交返回首次记录并标记
    duplicate=True，避免同一次运行被多次计入偏差均值、把校准门槛“刷”过去。
    """
    actual_duration_min = float(actual_duration_min)
    if not math.isfinite(actual_duration_min) or actual_duration_min <= 0:
        raise ValueError("actual_duration_min 必须为大于 0 的有限数值。")
    if device_count <= 0:
        raise ValueError("device_count 必须为正整数。")
    if status not in FEEDBACK_STATUSES:
        raise ValueError(
            f"status 必须是 {'、'.join(sorted(FEEDBACK_STATUSES))} 之一。"
        )
    if actual_power_kw is not None and (
        not math.isfinite(float(actual_power_kw)) or float(actual_power_kw) <= 0
    ):
        raise ValueError("actual_power_kw 必须为大于 0 的有限数值。")

    init_db()

    if evaluation_id:
        existing = get_feedback_by_evaluation(evaluation_id)
        if existing is not None:
            return {
                "status": "duplicate",
                "duplicate": True,
                "feedback_id": existing["feedback_id"],
                "evaluation_id": evaluation_id,
                "actual_duration_min": existing["actual_duration_min"],
                "raw_p80_minutes": existing["raw_p80_minutes"],
                "duration_deviation_pct": existing["duration_deviation_pct"],
                "deadline_missed": bool(existing["deadline_missed"]),
                "sla_basis": existing["sla_basis"],
                "deadline_at": None,
                "data_source": "measured",
                "benchmark_written": False,
                "benchmark_record_id": None,
                "warning": "该评估单已登记过实测反馈，本次未重复计入偏差统计。",
            }

    raw_p80 = raw_p80_minutes or estimated_duration_min
    duration_deviation_pct = None
    if raw_p80 and raw_p80 > 0:
        raw_diff = actual_duration_min - raw_p80
        duration_deviation_pct = round((raw_diff / raw_p80) * 100.0, 2)

    deadline_missed, sla_basis, deadline_at = _judge_sla(
        actual_duration_min=actual_duration_min,
        deadline_hours=deadline_hours,
        evaluated_at=evaluated_at,
        planned_start=planned_start,
        actual_start=actual_start,
    )
    if status == "timeout":
        deadline_missed = 1

    feedback_id = f"fb-{uuid4().hex}"
    created_at = datetime.now(timezone.utc).isoformat()
    benchmark = {"written": False}

    conn = connect_db()

    try:
        with conn:
            conn.execute(
                FEEDBACK_INSERT_SQL,
                (
                    feedback_id,
                    evaluation_id,
                    task_type,
                    model_name,
                    device_type,
                    device_count,
                    actual_duration_min,
                    float(raw_p80) if raw_p80 else None,
                    duration_deviation_pct,
                    float(actual_power_kw) if actual_power_kw else None,
                    status,
                    deadline_missed,
                    created_at,
                    "self_reported",
                    "measured_unverified",
                    "unverified",
                    evaluation_id or feedback_id,
                    int(workload_size) if workload_size else None,
                    float(raw_p80) if raw_p80 else None,
                    float(calibrated_duration_minutes) if calibrated_duration_minutes else None,
                    float(calibration_factor) if calibration_factor else None,
                    actual_start,
                    sla_basis,
                ),
            )

            # 成功的实测样本回写基准库；工作量为空时不回写，避免污染分位数。
            if status == "success" and workload_size and int(workload_size) > 0:
                measured_id = f"measured-{feedback_id}"
                try:
                    insert_history_row(
                        conn,
                        {
                            "record_id": measured_id,
                            "task_type": task_type,
                            "model_name": model_name,
                            "workload_size": int(workload_size),
                            "workload_unit": "items",
                            "device_type": device_type,
                            "device_count": device_count,
                            "duration_minutes": actual_duration_min,
                            "status": "success",
                            "data_source": "measured",
                        },
                        source_type="feedback_writeback",
                        source_reference=feedback_id,
                        trust_level="measured_unverified",
                        verification_status="unverified",
                        trace_id=evaluation_id or feedback_id,
                        quality_flags=["self_reported"],
                    )
                    benchmark = {"written": True, "record_id": measured_id}
                except sqlite3.IntegrityError:
                    benchmark = {"written": False, "reason": "duplicate_record"}
    finally:
        conn.close()

    return {
        "status": "success",
        "duplicate": False,
        "feedback_id": feedback_id,
        "evaluation_id": evaluation_id,
        "actual_duration_min": actual_duration_min,
        "raw_p80_minutes": float(raw_p80) if raw_p80 else None,
        "duration_deviation_pct": duration_deviation_pct,
        "deadline_missed": bool(deadline_missed),
        "sla_basis": sla_basis,
        "deadline_at": deadline_at,
        "data_source": "measured",
        "benchmark_written": benchmark["written"],
        "benchmark_record_id": benchmark.get("record_id"),
    }


def get_calibration_stats(
    *,
    task_type: str,
    model_name: str,
    device_count: int,
    workload_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    按与耗时估计完全相同的维度（任务类型 + 模型 + 卡数 + 工作量）聚合闭环偏差，
    避免旧实现只按“模型 + 卡数”聚合导致跨任务类型张冠李戴。
    """
    empty = {
        "sample_count": 0,
        "avg_deviation_pct": 0.0,
        "max_deviation_pct": 0.0,
        "deadline_miss_count": 0,
    }
    if not workload_size:
        return empty

    init_db()
    conn = connect_db()

    try:
        row = conn.execute(
            """
            SELECT
                COUNT(DISTINCT COALESCE(evaluation_id, feedback_id)) AS sample_count,
                AVG(duration_deviation_pct) AS avg_deviation_pct,
                MAX(duration_deviation_pct) AS max_deviation_pct,
                SUM(deadline_missed) AS deadline_miss_count
            FROM execution_feedbacks
            WHERE task_type = ?
              AND model_name = ?
              AND device_count = ?
              AND workload_size = ?
              AND status = 'success'
              AND raw_p80_minutes IS NOT NULL
              AND raw_p80_minutes > 0
              AND duration_deviation_pct IS NOT NULL
            """,
            (task_type, model_name, int(device_count), int(workload_size)),
        ).fetchone()

        if row is None or not row["sample_count"]:
            return empty

        return {
            "sample_count": int(row["sample_count"]),
            "avg_deviation_pct": round(row["avg_deviation_pct"] or 0.0, 2),
            "max_deviation_pct": round(row["max_deviation_pct"] or 0.0, 2),
            "deadline_miss_count": int(row["deadline_miss_count"] or 0),
        }
    finally:
        conn.close()


def get_model_deviation_summary(
    model_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    聚合分析历史预测偏差统计：按任务类型、模型、卡数、工作量分组，
    输出样本量、平均偏差、最大正偏差与 SLA 违约次数。
    """
    init_db()
    conn = connect_db()

    query = """
        SELECT
            task_type,
            model_name,
            device_count,
            COALESCE(workload_size, 0) AS workload_size,
            COUNT(DISTINCT COALESCE(evaluation_id, feedback_id)) AS sample_count,
            AVG(duration_deviation_pct) AS avg_deviation_pct,
            MAX(duration_deviation_pct) AS max_deviation_pct,
            SUM(deadline_missed) AS deadline_miss_count
        FROM execution_feedbacks
        WHERE raw_p80_minutes IS NOT NULL
          AND raw_p80_minutes > 0
          AND duration_deviation_pct IS NOT NULL
    """
    params = []
    if model_name:
        query += " AND model_name = ?"
        params.append(model_name)

    query += """
        GROUP BY task_type, model_name, device_count, COALESCE(workload_size, 0)
        ORDER BY model_name, task_type, device_count, workload_size
    """

    try:
        rows = conn.execute(query, params).fetchall()
        return [
            {
                "task_type": row["task_type"],
                "model_name": row["model_name"],
                "device_count": row["device_count"],
                "workload_size": row["workload_size"],
                "sample_count": row["sample_count"],
                "avg_deviation_pct": round(row["avg_deviation_pct"], 2) if row["avg_deviation_pct"] is not None else 0.0,
                "max_deviation_pct": round(row["max_deviation_pct"], 2) if row["max_deviation_pct"] is not None else 0.0,
                "deadline_miss_count": row["deadline_miss_count"] or 0,
            }
            for row in rows
        ]
    finally:
        conn.close()
