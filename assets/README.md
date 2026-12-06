# 数据资产目录

本目录是赛题3“多模态数据资产认知”的资产层，清单见 `manifest.json`。

| 资产 | 模态 | 来源 | 说明 |
|---|---|---|---|
| DOC-WO-001 | text | synthetic | 任务工单 T001：8 卡、8h 截止、6h 等待、2.0 kW |
| DOC-DEV-001 | text | synthetic | 910B 八卡节点示例配置与功率口径 |
| DOC-SLA-001 | text | synthetic | SLA-2026-001：超期协商与审计要求 |
| DOC-CARBON-001 | text | published | 青海 2023 年均因子 0.1796 kgCO2/kWh 的口径与边界 |
| TAB-BENCH-001 | table | synthetic | 基准组合、P80、样本量与证据不足缺口 |
| TAB-GRID-001 | table | published | GB 96 段半小时碳强度样本 |
| IMG-RACK-001 | image | synthetic | 任务—设备—站点—碳因子拓扑示意 |
| IMG-CURVE-001 | image | derived | 碳强度日内曲线（年均值锚定官方） |

约束：

- 每个资产带 `sha256`；哈希不一致时检索会跳过；
- 图像是“示意图 + 描述/关键词”，没有 OCR 或视觉大模型；
- 工单、设备配置、SLA 合同是演示样例，不是真实订单/法律文件；
- 新增/修改资产后运行 `python -c "import asset_store; asset_store.rebuild_corpus()"` 或重启应用。
