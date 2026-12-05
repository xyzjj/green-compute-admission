# 公开数据导出说明

本目录存放从公开来源检索、整理并规范化的数据，供 `providers/official.py` 与 App 的
“公开数据核验”页签使用。**不是**同一昇腾机房的生产数据，只用于方法验证。

## 文件

| 文件 | 行数 | 内容 | 可信度 |
|---|---|---|---|
| `qinghai_official_2021_2023.csv` | 21 | 青海/西北/全国 2021–2023 电力平均因子、青海发电结构、PUE | `published` |
| `gb_carbon_2023-01-01_48h.csv` | 96 | 英国电网 48 小时半小时碳强度（actual / forecast） | `published` |
| `eagle_jobs_2023-01-01.csv` | 7,643 | NREL Eagle 当日提交的全部作业 | `published` |
| `spec_power_2023-02-28.csv` | 11 | 北京单节点 CPU 服务器 11 档负载功率 | `published` |
| `manifest.json` | — | 来源、链接、条数、SHA-256、时区与限制 | — |

## 原始来源

- 青海因子：生态环境部/国家统计局《2021/2022/2023 年电力二氧化碳排放因子》
- 青海发用电量：国家能源局西北监管局《2023 年青海省发、用电量情况》
- 青海 PUE：工信部《加快国家绿色数据中心建设 助力推进新型工业化》
- GB 碳时序：NESO / National Grid ESO Carbon Intensity API
- Eagle 作业：NREL / OpenEI `nrel-eagle-supercomputer-jobs`
- SPEC 功率：SPECpower_ssj2008，结果编号 01231

具体 URL 见 `manifest.json` 和 CSV 的 `source_url` 列。

## 校验

```bash
python -m pytest test_official_data.py -q
```

测试会逐文件核对 SHA-256、GB 96 段连续性、Eagle 计数、回放指标与青海因子对齐。
`manifest.json` 里也记录了原始工作簿的 SHA-256；工作簿作为单独附件提交，不在此目录中。

## 边界（必须随结果说明）

- GB 碳时序不是青海电网；actual 是事后估计值，forecast 才是决策时点可用的值。
- Eagle 是 HPC 作业，不是 LLM 推理；GPU 为申请数；原始时间未标注时区。
- SPEC 功率是 CPU 服务器，不是昇腾 910B；只有负载阶段均值。
- 青海因子是年度平均值，不能识别日内窗口；PUE 为约值。
- 这些数据不能证明“同一昇腾机房的生产闭环”，也不能支撑“已实现物理减排”的表述。

## 许可与引用

各来源的许可与引用条款以原始站点为准；引用时保留发布机构、口径、时间范围与检索日期
（本批数据检索日期：2026-12-04）。`manifest.json` 的 `license_note` 已注明这一点。
