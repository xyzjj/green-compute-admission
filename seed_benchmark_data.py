"""
seed_benchmark_data.py
演示数据播种：阶梯基准样本 + 一次可追溯的演示闭环。

两条原则：
1. 幂等：基准样本用独立命名空间 + 稳定编号，重复执行不会重复写入；
   演示反馈先检查校准样本数，已达标就不再新增。
2. 可追溯：演示反馈不是凭空插入的假数据，而是先真实调用 evaluate_task
   生成评估凭据，再用该单号回填实测耗时，闭环链路与真实使用完全一致。

所有写入的数据均为 synthetic / measured_unverified，仅用于演示流程。
"""
import logging
import random

from history_store import get_calibration_stats, seed_demo_history

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("seed_data")

BASE_MODEL = "demo_model"
BASE_TASK = "batch_inference"
BASE_WORKLOAD = 10000

DEMO_INPUTS = {
    "task_type": BASE_TASK,
    "model_name": BASE_MODEL,
    "workload_size": BASE_WORKLOAD,
    "device_count": 8,
    "deadline_hours": 1.5,
    "max_wait_hours": 0.0,
    "power_kw": 2.0,
}


def _rows(model_name, task_type, workload_size, device_count, durations):
    return [
        {
            "task_type": task_type,
            "model_name": model_name,
            "workload_size": workload_size,
            "workload_unit": "items",
            "device_type": "SIMULATED_NPU",
            "device_count": device_count,
            "duration_minutes": duration,
            "status": "success",
            "data_source": "synthetic",
        }
        for duration in durations
    ]


# 阶梯基准：补齐 4 / 16 卡与 qwen 场景。
# 刻意不再重复 demo_model 8 卡：DEMO_HISTORY 已有 20 条同规格样本，
# 再加 15 条会改变最近秩 P80（82 → 80 分钟），让文档与演示用例对不上。
LADDER_BENCHMARK = [
    *_rows(BASE_MODEL, BASE_TASK, BASE_WORKLOAD, 4,
           [140, 142, 145, 148, 150, 152, 155, 158, 160, 162, 165, 168, 170, 172, 175]),
    *_rows("deepseek-r1-32b", BASE_TASK, 50000, 8,
           [265, 270, 275, 280, 285, 290, 295, 300, 305, 308, 310, 312, 315, 318, 320]),
    *_rows("deepseek-r1-32b", BASE_TASK, 50000, 16,
           [135, 138, 142, 146, 150, 153, 156, 160, 164, 168, 172, 175, 178, 182, 185]),
    # 旧版这里误写成 qw3n2.5-72b，导致这批样本永远不会被 qwen2.5-72b 命中。
    *_rows("qwen2.5-72b", BASE_TASK, 20000, 8,
           [85, 88, 90, 92, 95, 98, 100, 102, 105, 108, 110, 112, 115, 118, 120]),
    *_rows("qwen2.5-72b", BASE_TASK, 20000, 16,
           [45, 48, 50, 52, 54, 56, 58, 60, 62, 64, 65, 66, 68, 69, 70]),
]

# 演示闭环：5 条正偏差反馈，使 82 分钟的基准被上浮到约 95 分钟。
DEMO_ACTUAL_DURATIONS = [92.0, 94.0, 95.0, 96.0, 97.0]

# ============================================================
# 扩展合成基准：让界面上的任务类型 / 模型 / 卡数 / 规模组合不再大量 hold
# ============================================================
# 参考点取自 DEMO_HISTORY 的均值量级；扩展样本只是“同形状、不同规格”的合成数据，
# 用于演示匹配与分位数计算，不代表任何真实设备性能。
REFERENCE = {
    "demo_model": {"task": "batch_inference", "workload": 10000, "devices": 8, "mean": 72.0},
    "qwen2.5-72b": {"task": "batch_inference", "workload": 20000, "devices": 8, "mean": 105.0},
    "deepseek-r1-32b": {"task": "batch_inference", "workload": 50000, "devices": 16, "mean": 160.0},
    "pangu_alpha": {"task": "lora_finetune", "workload": 5000, "devices": 8, "mean": 210.0},
}

TASK_FACTOR = {
    "batch_inference": 1.0,
    "lora_finetune": 2.2,
    "embedding": 0.45,
    "pretrain": 5.0,
}

SAMPLES_PER_CONFIG = 15
CATALOG_SEED = 20261204


def _catalog_specs():
    specs = []
    # demo_model：2/4/8/16 卡 × 4 个规模；刻意不含 8 卡 10000 条，
    # 保持 DOC 演示用例的 20 条样本与 P80=82 不被改写。
    for workload in (1000, 5000, 20000, 50000):
        for devices in (2, 4, 8, 16):
            specs.append(("batch_inference", "demo_model", workload, devices))

    # qwen：排除 8/16 卡 × 20000 条（已有内置 20 + 阶梯 15 条）
    for workload in (10000, 25000, 50000):
        for devices in (4, 8, 16, 32):
            specs.append(("batch_inference", "qwen2.5-72b", workload, devices))

    # deepseek：排除 16 卡 × 50000 条，避免改写用例 4 的基准
    for workload in (25000, 100000):
        for devices in (8, 16, 32):
            specs.append(("batch_inference", "deepseek-r1-32b", workload, devices))
    for devices in (8, 32):
        specs.append(("batch_inference", "deepseek-r1-32b", 50000, devices))

    # pangu：batch 与 lora 两类任务；lora 只到 5000 条，
    # 让 lora/8/10000 仍然是“证据不足”的 hold 演示。
    for workload in (5000, 10000, 25000):
        for devices in (8, 16):
            specs.append(("batch_inference", "pangu_alpha", workload, devices))
    for workload in (1000, 5000):
        for devices in (8, 16):
            specs.append(("lora_finetune", "pangu_alpha", workload, devices))
    return specs


def _expected_minutes(task_type, model_name, workload, devices):
    ref = REFERENCE[model_name]
    task_factor = TASK_FACTOR.get(task_type, 1.0)
    if model_name == "pangu_alpha":
        # pangu 的参考点是 lora；batch 相对更快，lora 保持 1.0
        task_factor = 0.55 if task_type == "batch_inference" else 1.0
    return (
        ref["mean"]
        * (workload / ref["workload"]) ** 0.9
        * (ref["devices"] / devices) ** 0.85
        * task_factor
    )


def _build_catalog():
    rng = random.Random(CATALOG_SEED)
    rows = []
    for task_type, model_name, workload, devices in _catalog_specs():
        mean = _expected_minutes(task_type, model_name, workload, devices)
        for _ in range(SAMPLES_PER_CONFIG):
            duration = round(mean * rng.uniform(0.88, 1.14), 1)
            rows.append({
                "task_type": task_type,
                "model_name": model_name,
                "workload_size": workload,
                "workload_unit": "items",
                "device_type": "SIMULATED_NPU",
                "device_count": devices,
                "duration_minutes": max(duration, 1.0),
                "status": "success",
                "data_source": "synthetic",
            })
    return rows


CATALOG_BENCHMARK = _build_catalog()


def seed_ladder_benchmark() -> dict:
    """注入阶梯基准样本（独立命名空间，幂等）。"""
    namespace = seed_demo_history(LADDER_BENCHMARK, namespace="builtin-ladder-v1")
    logger.info("阶梯基准已注入命名空间 %s（%d 条）", namespace, len(LADDER_BENCHMARK))
    return {"namespace": namespace, "rows": len(LADDER_BENCHMARK)}


def seed_catalog_benchmark() -> dict:
    """注入扩展合成基准（多任务 / 多模型 / 多卡数 / 多规模，幂等）。

    只是 synthetic 样本，用于让准入评估在常见组合上有足够样本；
    不代表真实设备性能，也不会被统计成 measured。
    """
    namespace = seed_demo_history(CATALOG_BENCHMARK, namespace="builtin-catalog-v1")
    logger.info("扩展基准已注入命名空间 %s（%d 条）", namespace, len(CATALOG_BENCHMARK))
    return {"namespace": namespace, "rows": len(CATALOG_BENCHMARK)}


def reset_demo_feedback() -> int:
    """清空 demo_model 的演示反馈与实测回写，恢复“未校准”的初始演示状态。

    只删除带 evaluation_id 的反馈（演示反馈）与对应的 measured 回写，
    不动用户手工录入的其他数据；录制用例 1 前执行一次即可。
    """
    import history_store

    history_store.init_db()
    conn = history_store.connect_db()
    try:
        with conn:
            rows = conn.execute(
                "select evaluation_id from execution_feedbacks "
                "where model_name='demo_model' and evaluation_id is not null"
            ).fetchall()
            ids = [row["evaluation_id"] for row in rows]
            conn.execute(
                "delete from execution_feedbacks "
                "where model_name='demo_model' and evaluation_id is not null"
            )
            conn.execute(
                "delete from history where record_id like 'measured-%' and model_name='demo_model'"
            )
    finally:
        conn.close()

    logger.info("已清空 %d 条演示反馈；用例 1 恢复到未校准状态。", len(ids))
    return len(ids)


def seed_demo_feedback() -> int:
    """生成 5 次真实评估并回填实测耗时，驱动同规格校准。

    返回本次新增的反馈条数；已达标时返回 0（避免重复点击不断制造评估凭据）。
    """
    import business

    stats = get_calibration_stats(
        task_type=BASE_TASK,
        model_name=BASE_MODEL,
        device_count=8,
        workload_size=BASE_WORKLOAD,
    )
    current = int(stats.get("sample_count") or 0)
    remaining = len(DEMO_ACTUAL_DURATIONS) - current
    if remaining <= 0:
        logger.info("闭环样本已达标，跳过演示反馈注入。")
        return 0

    written = 0
    for actual_minutes in DEMO_ACTUAL_DURATIONS[:remaining]:
        evaluation = business.evaluate_task(**DEMO_INPUTS)
        feedback = business.submit_execution_feedback(
            evaluation_id=evaluation["evaluation_id"],
            actual_duration_min=actual_minutes,
            actual_power_kw=float(DEMO_INPUTS["power_kw"]),
        )
        if not feedback.get("duplicate"):
            written += 1

    logger.info("演示闭环完成：新增 %d 条反馈（评估单号均已落盘）", written)
    return written


def run_seed(with_feedback: bool = False) -> None:
    """默认只注入基准样本；加 --with-feedback 才注入 5 条演示反馈。

    演示反馈会让 demo_model/8/10000 进入校准状态，从而改变用例 1 的演示数字；
    因此默认不注入，避免“跑一次种子脚本把基准演示改掉”。
    """
    logger.info("1. 注入阶梯基准历史……")
    seed_ladder_benchmark()

    logger.info("2. 注入扩展合成基准（多任务 / 多卡）……")
    seed_catalog_benchmark()

    if with_feedback:
        logger.info("3. 生成演示闭环（5 次评估 + 5 条实测反馈）……")
        written = seed_demo_feedback()
        logger.info("演示闭环新增反馈：%d 条", written)
    else:
        logger.info("未请求演示反馈；如需校准演示，请在 App 中点击“注入 5 条演示反馈”。")

    logger.info("全部初始化完成，可启动 Streamlit 体验完整链路。")


if __name__ == "__main__":
    import sys

    if "--reset-feedback" in sys.argv:
        removed = reset_demo_feedback()
        print(f"removed {removed} demo feedback rows")
    else:
        run_seed(with_feedback="--with-feedback" in sys.argv)
