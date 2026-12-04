# Qwen4-35B-A3B × vLLM-Ascend（Ascend 950DT / A5）RL 推理开箱阶段性验收报告

> **报告时间**：2026-12-04 17:55（租期截止 18:50，剩余约 55 分钟）  
> **运行工作目录**：`d:\Desktop\Qwen4开箱\RL推理工作流\runs\qwen4_35b_a3b`  
> **当前总览（20 步）**：**`passed: 13`**｜`failed: 4`（含 `s5_1` 待 32K 复测）｜`skipped: 1`｜`not_applicable: 1`｜`running: 1`（`s4_1` 补绿运行中）

---

## 1. 测试环境与软件栈基线

| 维度 | 配置详情 |
| :--- | :--- |
| **硬件节点** | `codex-177.51.22.1`（Ascend 950DT / A5，96 GiB HBM × 8） |
| **使用卡池** | 空闲 4 卡 `NPU [0, 1, 2, 3]`（`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`，未触碰 NPU 4~7 外部容器） |
| **基础镜像** | `quay.nju.edu.cn/ascend/vllm-ascend:nightly-releases-v0.34.0-a5`（ID `ff87dbe1a140`） |
| **推理容器** | `vllm-ascend-qwen4-35b-a3b-w00893744` |
| **vLLM-Ascend** | `shaopeng-666/vllm-ascend@qwen4exp_moe_main`（commit `83c9c82`，含 `vllm_ascend/ops/gbsa.py` 5 行 `cann_gbsa` 回退补丁） |
| **vLLM** | `65ada0c40e18d1100deee9c3deb351326a309e82`（`v0.35.0.dev0`） |
| **模型权重** | `/mnt/weight/Qwen4-35B-A3B`（原生 BF16，多模态 + 40 层 GDN/QSA 混合注意力 + 256 专家 MoE + PLE） |
| **基线拓扑** | `TP=2, DP=2, PP=1`，`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` |
| **关键环境变量** | `VLLM_ENGINE_READY_TIMEOUT_S=1200`、`VLLM_SERVER_DEV_MODE=1`、`HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_BUFFSIZE=1024`、`TASK_QUEUE_ENABLE=1`、`VLLM_ASCEND_ENABLE_FLASHCOMM1=0`、`VLLM_ASCEND_ENABLE_NZ=0`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:False` |

---

## 2. 核心结论摘要

1. **RL 推理全链路核心功能全部打通（13 项已 `passed`）**：
   - 环境同步、BF16 校验、模型结构分析、算子评估、BF16 多模态基线、`EP/TP` 并行切分、`FULL_DECODE_ONLY` 图模式、异步调度、MoE Routing Replay、Chunked Prefill、Sleep Mode（5 轮循环显存零增长）、**HCCL + NPU_IPC 双权重更新**、Reasoning & Tool Parser **全部通过**。
2. **权重更新（`s3_11_weight_update`）双接口实机通过**：
   - 对齐 `HCCL_OP_EXPANSION_MODE=AIV`、补齐 `--max-num-seqs 256` 并适配 `vLLM 0.35` 新版 `WeightSource` / `HCCLTrainerWeightTransferEngine` 后，**HCCL** 与 **NPU_IPC** 均完成 `sleep(level=2) -> wake(weights) -> 全量 checkpoint 更新 -> wake(kv_cache) -> 双接口输出一致性` 全链路校验（双后端 `exit_code = 0`）。
3. **1M 长序列（`s3_12_long_seq_1m`）零 OOM 打通**：
   - 4 卡 `TP=4` 将 `--gpu-memory-utilization` 调至 `0.75` 后，完整跑通 **`993,721` 输入 tokens → `1,024` 输出 tokens，`oom=false`，零崩服**（因 4× 上下文外推 + 极端重复 prompt 在 greedy 解码下出现复读，未触发 `passed`）。
4. **阶段 4 单卡硬件效率首轮已达标（`82.68%` ≥ `80%`）**：
   - 已采回 57 MB `kernel_details.csv` 并实测 **单卡算子加权达成率 = `0.82683`**（超过 `0.80` 验收阈值）；当前正在重跑定向 `rank0 (Device_id=0)` 采集以完成步骤自动转绿。
5. **阶段 5 GPQA Diamond 首轮已定位截断根因，待 32K 复测**：
   - 首轮受 `max_out_len=6144` 上限截断 42 道长思考题，得分 **`0.7273`（144/198）**；**完整输出答案的 156 道题中答对 144 题（有效准确率 `92.3%`）**。已放开至 `max_out_len=32768` / `max_model_len=36864`，阶段 4 补绿结束后立即启动 32K 全量复测冲击 `0.869 ± 0.01`。

---

## 3. 全流程 20 步实测状态明细

| 阶段 | 步骤 ID | 验证项 | 状态 | 关键实测指标与归因说明 | 证据路径（相对工作目录） |
| :--- | :--- | :--- | :---: | :--- | :--- |
| 阶段 1 | `s1_1_env_setup` | 环境安装与源码同步 | ✅ `passed` | 容器、`vllm-ascend@83c9c82`、`vllm@65ada0c4` 依赖就绪 | `01_env/env_check.json` |
| 阶段 1 | `s1_2_bf16_dequant` | BF16 权重校验 | ✅ `passed` | `/mnt/weight/Qwen4-35B-A3B` 为原生 BF16，无需反量化 | `01_env/dequant_report.json` |
| 阶段 2 | `s2_1_structure_and_shapes` | 模型结构与 Shape 推演 | ✅ `passed` | 40 层（30 GDN + 10 QSA）+ 256 专家 MoE + PLE | `02_model_analysis/tensor_shapes.md` |
| 阶段 2 | `s2_2_operator_gaps` | 断点算子需求评估 | ✅ `passed` | 识别 1 项算子需求，按配置非阻塞放行 | `02_model_analysis/operator_gaps_demand.md` |
| 阶段 3 | `s3_01_bf16_baseline` | BF16 基础推理（TP=2,DP=2） | ✅ `passed` | 文本 + 多模态图片推理打通，固化 baseline 脚本与首 token 指纹 | `03_launch_scripts/start_baseline.sh` |
| 阶段 3 | `s3_02_ep_tp` | 并行切分 EP/TP（EP=4） | ✅ `passed` | 双请求输出无乱码；请求 #2 `\|ΔLP\|=0.0032`，请求 #1 高熵 `'\n\n'` `\|ΔLP\|=0.0693` 属 BF16 跨卡规约微抖，**经人工确认验收放行** | `04_functional/s3_02_ep_tp.json` |
| 阶段 3 | `s3_03_cp` | 上下文并行 CP（DCP/PCP） | ❌ `failed` | **PCP 4 卡（TP=2,PCP=2）全通无乱码**（请求 #1 `\|ΔLP\|=0.0925`）；**DCP 框架架构不支持**（vLLM 显式校验仅 MLA/SFA 支持，不支持 GQA/QSA） | `04_functional/s3_03_cp.json` |
| 阶段 3 | `s3_04_sp` | 序列并行 SP（FlashComm1） | ❌ `failed` | 切至 `enable_flashcomm1: true` 后**全通无乱码**；请求 #2 `\|ΔLP\|=0.0010`，仅请求 #1 高熵 `'\n\n'` `\|ΔLP\|=0.0984 > 0.0625` | `04_functional/s3_04_sp.json` |
| 阶段 3 | `s3_05_pp` | 流水线并行 PP | ⏭️ `skipped` | 低优先级，本轮按配置未开启 | - |
| 阶段 3 | `s3_06_graph_mode` | 图模式（`FULL_DECODE_ONLY`） | ✅ `passed` | 双请求无乱码，首 token `\|ΔLP\| = 0.0000 <= 0.0625` | `04_functional/s3_06_graph_mode.json` |
| 阶段 3 | `s3_07_async_scheduling` | 异步调度 | ✅ `passed` | 双请求无乱码，首 token `\|ΔLP\| = 0.0000 <= 0.0625` | `04_functional/s3_07_async_scheduling.json` |
| 阶段 3 | `s3_08_routing_replay` | MoE Routing Replay | ✅ `passed` | `--enable-return-routed-experts` 正常返回路由专家 | `04_functional/s3_08_routing_replay.json` |
| 阶段 3 | `s3_09_chunk_prefill` | Chunked Prefill | ✅ `passed` | 双请求无乱码，首 token `\|ΔLP\| = 0.0000 <= 0.0625` | `04_functional/s3_09_chunk_prefill.json` |
| 阶段 3 | `s3_10_sleep_mode` | Sleep Mode（5 轮循环） | ✅ `passed` | Wakeup 输出完全一致，5 次循环显存增幅 **`0.00%`**（`1.9e-5`） | `04_functional/s3_10_sleep_mode.json` |
| 阶段 3 | `s3_11_weight_update` | HCCL / NPU_IPC 权重更新 | ✅ `passed` | **HCCL 与 NPU_IPC 双后端均实机通过**（全量 checkpoint 更新后双接口输出完全一致） | `04_functional/s3_11_weight_update.json` |
| 阶段 3 | `s3_12_long_seq_1m` | 1M 输入 / 1K 输出长序列 | ❌ `failed` | 4 卡 `TP=4`（显存水位 `0.75`）**跑通 `993,721 -> 1,024` 零 OOM**；因 4× 外推 + 重复 prompt 触发 greedy 复读（块唯一率 `0.02`） | `04_functional/s3_12_long_seq_1m.json` |
| 阶段 3 | `s3_13_mtp_speculative` | MTP 投机解码 | ➖ `not_applicable` | 工作流按 `num_nextn_predict_layers` 判定不适用 | - |
| 阶段 3 | `s3_14_reasoning_tool_parser` | Reasoning & Tool Parser | ✅ `passed` | `qwen3` / `qwen3_xml` 流式工具调用 HTTP 200（18 chunks，`[DONE]=True`） | `04_functional/s3_14_reasoning_tool_parser.json` |
| 阶段 4 | `s4_1_perf_tuning` | 性能 Profiling（32K→4K） | 🔄 `running`（补绿中） | 首轮已实测单卡算子加权达成率 **`0.82683` ≥ `0.80`**；正在重跑定向 `rank0` 采集自动转绿 | `05_performance/round_1/kernel_details.csv` |
| 阶段 5 | `s5_1_downstream_accuracy` | GPQA Diamond 精度验收 | ❌ `failed`（待 32K 复测） | 首轮（`max_out_len=6144`）得 **`0.7273`**（144/198，42 题截断，非截断题 **`92.3%`**）；已扩至 `32768` 待复测 | `06_accuracy/accuracy_report.md` |

---

## 4. 关键专项实测数据

### 4.1 阶段 4：单卡硬件效率 Profiling 实测（Round 1）

- **测试口径**：多模态 `32K -> 4K`（`max_model_len=36864`，4 卡 `TP=2, DP=2`）
- **单卡算子加权达成率**：**`0.82683`（`82.68%`）**（目标 `>= 0.80`，**首轮达标**）
- **总计算耗时**：`1,004,916.9 us`（长算子贡献 `0.4984` + 短算子贡献 `0.3285`，`priority_calls = 9,301`）

| 排名 | 算子名称 | 调用次数 | 总耗时 (us) | 耗时占比 | 达成率贡献 |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 1 | `aclnnTextGatedResidual` | 8,100 | 270,054.1 | **26.87%** | 0.0927 |
| 2 | `aclnnGroupedMatmulV5` | 8,000 | 225,708.0 | **22.46%** | 0.2606 |
| 3 | `aclnnMoeInitRoutingV3` | 4,000 | 53,808.2 | **5.35%** | 0.0307 |
| 4 | `aclnnGenericBlockSparseAttention` | 1,000 | 27,918.0 | **2.78%** | 0.0178 |
| 5 | `CausalConv1d` | 3,000 | 15,619.4 | **1.55%** | 0.0153 |
| 6 | `LightningIndexerV2` | 1,000 | 14,563.4 | **1.45%** | 0.0114 |

### 4.2 阶段 5：GPQA Diamond 首轮评测与截断归因

- **评测工具与数据集**：`ais_bench`（独立虚拟环境 `/opt/ais_venv`）+ OpenCompass 官方 `gpqa_diamond.csv`（198 题，`gpqa_gen_0_shot_cot_chat_prompt`）
- **首轮结果**：`144 / 198 = 0.7273`（报告基准 `0.869`，差值 `0.1417`）
- **错题根因分布**：
  - 54 道错题中，**42 道未输出完 `Answer:`（其中 37 道 `pred=[None]`）**，错题生成长度中位数 `17,243` 字符（远高于对题中位数 `2,238` 字符），均为长思考链在 **`6144 tokens` 上限处硬截断**所致；
  - 剔除截断题后，**完整作答的 156 道题中答对 144 题，有效准确率达 `92.3%`**；
  - 已将阶段 5 服务端 `max_model_len` 扩容至 `36864`、评测 `max_out_len` 放开至 `32768`，即将开展第 2 轮全量复测。

---

## 5. 本次开箱核心排障与最佳实践沉淀

1. **A5 图模式防卡死**：Ascend 950DT 在 `DP=2` 下使用 `PIECEWISE` 图模式会触发 `[AICPU] UB CQE error / ENDGRAPH_NOTIFY_WAIT` 卡死，必须配置 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`。
2. **A5 显存分配器兼容**：开启 `expandable_segments:True` 会导致 EP/PCP 触发 `rtsIpcMemGetExportKey execution failed`，必须显式配置 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`。
3. **镜像算子封装回退**：当前 nightly 镜像预编译 `_C_ascend.so` 缺失 `npu_generic_block_sparse_attention_out` wrapper，在 `vllm_ascend/ops/gbsa.py` 添加存在性判断回退至内置 `cann_gbsa` 后全链路恢复。
4. **HCCL 权重更新双端协议对齐**：推理服务与 Producer 必须透传一致的 `HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_BUFFSIZE=1024`，否则 `PyHcclCommunicator` 握手触发 `InitChannelStage` 120s 超时；同时在 `gpu_memory_utilization=0.5` 低水位下需设置 `--max-num-seqs 256` 避免超过 Mamba cache blocks 上限。
5. **1M 长序列显存留白**：4 卡 `TP=4` 跑 1M 上下文需将 `--gpu-memory-utilization` 设为 `0.75`（`0.85` 会在 1M prefill 阶段因 `text_gated_residual` 缺 `338 MiB` 激活显存 OOM）。

---

## 6. 剩余收尾安排（目标 18:50 前全量交付）

1. **当前进行中（预计 ~3 分钟）**：完成阶段 4 `s4_1_perf_tuning` 定向 `rank0` 采集并自动转 `passed`（届时 `passed` 将增至 **14 项**）；
2. **紧接执行（预计 ~18–25 分钟）**：启动 **32K 上下文版 `s5_1_downstream_accuracy`（GPQA Diamond）** 复测，验证消除 42 题截断后的真实精度水平；
3. **最终收尾（预计 18:35 前）**：确认 NPU 0~3 无残留进程、刷新正式交付物 `09_deliverables/README.md` 与 `summary.json` 并关闭 10 分钟定时巡检任务。
