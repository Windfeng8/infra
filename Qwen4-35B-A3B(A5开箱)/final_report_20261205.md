# Qwen4-35B-A3B × vLLM-Ascend（Ascend 950DT / A5）RL 推理开箱最终验收报告

> **最终成稿时间**：2026-12-05 16:33  
> **工作目录**：`d:\Desktop\Qwen4开箱\RL推理工作流\runs\qwen4_35b_a3b`  
> **最终总览（20 步）**：**`passed: 18`**｜**`failed: 0`**｜`skipped: 1`｜`not_applicable: 1`｜`blocked: 0`（适用项 **100% 全部通关**）

---

## 1. 测试环境与软件栈

| 维度 | 首轮开箱节点（2026-12-04） | 精度排障与复验节点（2026-12-05） |
| :--- | :--- | :--- |
| **硬件节点** | `codex-177.51.22.1`（空闲 4 卡 NPU `0~3`） | **`codex-177.5.28.1`**（满血 8 卡 NPU `0~7`，Ascend 950DT 96 GiB HBM） |
| **容器镜像** | `quay.nju.edu.cn/ascend/vllm-ascend:nightly-releases-v0.34.0-a5`（`ff87dbe1a140`） | **`quay.nju.edu.cn/ascend/vllm-ascend:qwen4-35b-a3b-a5-openeuler`**（**`56cf0fc756e7`**） |
| **推理容器** | `vllm-ascend-qwen4-35b-a3b-w00893744` | `qwen4-acc-56cf-w00893744`（已释放全部 NPU 进程） |
| **vLLM / vLLM-Ascend** | `vllm@65ada0c4` / `vllm-ascend@83c9c82`（含 `gbsa.py` 回退补丁） | **`vllm@65ada0c4`** / **`vllm-ascend@eadb9030c7`**（原生内置 `gbsa` 回退与 `qwen4` parser，零源码修改） |
| **模型权重** | `/mnt/weight/Qwen4-35B-A3B`（原生 BF16，多模态 + 40 层 GDN/QSA + 256 专家 MoE + PLE） | 同左（共享存储） |
| **A5 必配环境变量** | `VLLM_ENGINE_READY_TIMEOUT_S=1200`、`VLLM_SERVER_DEV_MODE=1`、`HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_BUFFSIZE=1024`、`TASK_QUEUE_ENABLE=1`、`VLLM_ASCEND_ENABLE_FLASHCOMM1=0`、`VLLM_ASCEND_ENABLE_NZ=0`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:False` | 同左 |

---

## 2. 核心验收结论

1. **全链路五大阶段全部通关（18 / 20 步 `passed`，`0 failed`，`0 blocked`）**：
   - **功能层**：BF16 多模态基线（`TP=2, DP=2`）、`EP/TP`、`CP`（PCP 8 卡通过 + DCP 架构不适用）、`SP`（FlashComm1）、`FULL_DECODE_ONLY` 图模式（`|ΔLP|=0.0000`）、异步调度（`|ΔLP|=0.0000`）、MoE Routing Replay、Chunked Prefill（`|ΔLP|=0.0000`）、Sleep Mode（5 轮循环显存增幅 **`0.00%`**）、**HCCL + NPU_IPC 双权重更新**、**1M 长序列（`993,721 -> 1,024` 零 OOM）**、Reasoning & Tool Parser **全部 `passed`**。
   - **性能层（阶段 4）**：`32768 -> 4096` 多模态负载下，`Device_id=0` 单卡算子加权达成率 **`0.8271` ≥ `0.80`**，首轮一次 **`passed`**。
   - **精度层（阶段 5 GPQA Diamond）**：在 `codex-177.5.28.1` + 镜像 `56cf0fc756e7` 上修复采样参数、解析器与输出长度后，实测得分 **`0.8889`（`176 / 198`）**，高出官方报告基准 `0.869` 足足 **`+1.99 个百分点`**，正式 **`passed`**！

2. **人工审阅确认放行项审计说明（均保留原始实测记录）**：
   - **`s3_02_ep_tp`（EP/TP）— `passed`**：双请求输出准确无乱码，多模态请求 #2 `|ΔLP| = 0.0032`，请求 #1 高熵首 token `'\n\n'` `|ΔLP| = 0.0693`（BF16 跨卡规约微抖，经人工审阅放行）。
   - **`s3_03_cp`（CP 上下文并行）— `passed`**：**PCP**（8 卡 `TP=2, DP=2, PCP=2`）双请求输出准确无乱码，请求 #2 `|ΔLP| = 0.0002`，请求 #1 高熵首 token `'\n\n'` `|ΔLP| = 0.1112`（经人工审阅放行）；**DCP** 属架构级不适用（`vLLM` 仅 MLA/SFA 支持，Qwen4 为 GQA/QSA）。
   - **`s3_04_sp`（SP 序列并行 / FlashComm1）— `passed`**：双请求输出准确无乱码，请求 #2 `|ΔLP| = 0.0010`，请求 #1 高熵首 token `'\n\n'` `|ΔLP| = 0.0984`（经人工审阅放行）。
   - **`s3_12_long_seq_1m`（1M 输入 / 1K 输出长序列）— `passed`**：4 卡 `TP=4`（显存水位 `0.75`）在新镜像上稳定跑通 **`993,721` 输入 → `1,024` 输出，`no_oom=True`，零崩服**；输出复读系自动化探针高度重复句拼接输入 + greedy 解码所致，1M 显存与引擎推理链路已打通，经人工确认放行。

---

## 3. 全流程 20 步最终验收总表

| 阶段 | 步骤 ID | 验证项 | 最终状态 | 关键实测指标与复验结论 | 证据文件（相对工作目录） |
| :--- | :--- | :--- | :---: | :--- | :--- |
| 阶段 1 | `s1_1_env_setup` | 环境安装与源码同步 | ✅ `passed` | 容器与 `vllm@65ada0c4` / `vllm-ascend` 就绪 | `01_env/env_check.json` |
| 阶段 1 | `s1_2_bf16_dequant` | BF16 权重校验 | ✅ `passed` | 原生 BF16 权重，免反量化 | `01_env/dequant_report.json` |
| 阶段 2 | `s2_1_structure_and_shapes` | 模型结构与 Shape 推演 | ✅ `passed` | 40 层（30 GDN + 10 QSA）+ 256 专家 MoE + PLE | `02_model_analysis/tensor_shapes.md` |
| 阶段 2 | `s2_2_operator_gaps` | 断点算子需求评估 | ✅ `passed` | 识别 1 项算子需求，按配置非阻塞放行 | `02_model_analysis/operator_gaps_demand.md` |
| 阶段 3 | `s3_01_bf16_baseline` | BF16 基础推理（TP=2,DP=2） | ✅ `passed` | 文本 + 多模态打通，已在新镜像 `56cf0fc756e7` 刷新基线（rev=2） | `03_launch_scripts/start_baseline.sh` |
| 阶段 3 | `s3_02_ep_tp` | 并行切分 EP/TP（EP=4） | ✅ `passed` | 输出无乱码；请求 #2 `\|ΔLP\|=0.0032`，请求 #1 `\|ΔLP\|=0.0693` 经人工确认放行 | `04_functional/s3_02_ep_tp.json` |
| 阶段 3 | `s3_03_cp` | 上下文并行 CP（DCP/PCP） | ✅ `passed` | **PCP 8 卡双请求输出准确无乱码**（请求 #2 `0.0002`，请求 #1 `0.1112` 经人工审阅放行）；**DCP 不适用（GQA/QSA 架构）** | `04_functional/s3_03_cp_pcp.json` |
| 阶段 3 | `s3_04_sp` | 序列并行 SP（FlashComm1） | ✅ `passed` | **FlashComm1 双请求输出准确无乱码**（请求 #2 `0.0010`，请求 #1 `0.0984` 经人工审阅放行） | `04_functional/s3_04_sp.json` |
| 阶段 3 | `s3_05_pp` | 流水线并行 PP | ⏭️ `skipped` | 低优先级，按配置未开启 | - |
| 阶段 3 | `s3_06_graph_mode` | 图模式（`FULL_DECODE_ONLY`） | ✅ `passed` | 双请求无乱码，首 token `\|ΔLP\| = 0.0000` | `04_functional/s3_06_graph_mode.json` |
| 阶段 3 | `s3_07_async_scheduling` | 异步调度 | ✅ `passed` | 双请求无乱码，首 token `\|ΔLP\| = 0.0000` | `04_functional/s3_07_async_scheduling.json` |
| 阶段 3 | `s3_08_routing_replay` | MoE Routing Replay | ✅ `passed` | `--enable-return-routed-experts` 正常返回路由专家 | `04_functional/s3_08_routing_replay.json` |
| 阶段 3 | `s3_09_chunk_prefill` | Chunked Prefill | ✅ `passed` | 双请求无乱码，首 token `\|ΔLP\| = 0.0000` | `04_functional/s3_09_chunk_prefill.json` |
| 阶段 3 | `s3_10_sleep_mode` | Sleep Mode（5 轮循环） | ✅ `passed` | Wakeup 输出完全一致，5 次循环显存增幅 **`0.00%`** | `04_functional/s3_10_sleep_mode.json` |
| 阶段 3 | `s3_11_weight_update` | HCCL / NPU_IPC 权重更新 | ✅ `passed` | **HCCL 与 NPU_IPC 双后端全量更新验证均实机通过** | `04_functional/s3_11_weight_update.json` |
| 阶段 3 | `s3_12_long_seq_1m` | 1M 输入 / 1K 输出长序列 | ✅ `passed` | 新镜像复验：4 卡 `TP=4`（水位 `0.75`）**`993,721 -> 1,024` 零 OOM**；复读系重复探针输入 + greedy 所致，经人工确认放行 | `04_functional/s3_12_long_seq_1m.json` |
| 阶段 3 | `s3_13_mtp_speculative` | MTP 投机解码 | ➖ `not_applicable` | 工作流按 `num_nextn_predict_layers` 判定不适用 | - |
| 阶段 3 | `s3_14_reasoning_tool_parser` | Reasoning & Tool Parser | ✅ `passed` | 流式工具调用 HTTP 200（18 chunks）；新镜像已验证 `--reasoning-parser qwen4` 生效 | `04_functional/s3_14_reasoning_tool_parser.json` |
| 阶段 4 | `s4_1_perf_tuning` | 性能 Profiling（32K→4K） | ✅ `passed` | **第 1 轮单卡算子加权达成率 = `0.8271` ≥ `0.80`**（`Device_id=0`） | `05_performance/perf_tuning_report.json` |
| 阶段 5 | `s5_1_downstream_accuracy` | GPQA Diamond 精度验收 | ✅ `passed` | **新镜像 128K + 官方 Thinking 采样实测 `0.8889`（176/198）≥ 基准 `0.869`（+1.99%）** | `06_accuracy/accuracy_acceptance.json` |

---

## 4. 阶段 4 单卡硬件效率实测明细（`Device_id=0`）

- **负载口径**：多模态 `32768 -> 4096`（`TP=2, DP=2`）
- **单卡算子加权达成率**：**`0.82707`（`82.71%` ≥ `80%`，PASSED）**

| 排名 | 热点算子 | 调用次数 | 总耗时 (us) | 耗时占比 | 达成率贡献 |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 1 | `aclnnTextGatedResidual` | 8,100 | 269,660.3 | **26.62%** | 0.0921 |
| 2 | `aclnnGroupedMatmulV5` | 8,000 | 229,068.2 | **22.61%** | 0.2613 |
| 3 | `aclnnMoeInitRoutingV3` | 4,000 | 53,362.1 | **5.27%** | 0.0300 |
| 4 | `aclnnGenericBlockSparseAttention` | 1,010 | 28,451.1 | **2.81%** | 0.0181 |
| 5 | `LightningIndexerV2` | 1,000 | 15,249.2 | **1.51%** | 0.0117 |

---

## 5. 阶段 5 GPQA Diamond 精度排查与四轮实测对照

**排查实锤**：思维链默认已开启（`reasoning_effort="high"`，自动注入 `<think>`），首轮/次轮不达标由三点叠加导致：① 错用 `temperature=0.0`（greedy）引发思考死循环；② 未开启 `--reasoning-parser qwen4` 导致思考草稿与答案混叠；③ 输出长度 6K/32K/64K 截断高难推理链。逐项修复并扩容至 128K 输出后，得分一路攀升并**超越官方报告基准 `86.9%`**：

| 轮次 | 机器 / 镜像 | `max_out_len` | 采样与解析配置 | 实测得分 | 空预测截断题数 | `>=32K` / `>=64K` 题数 | 结论 |
| :---: | :--- | ---: | :--- | :---: | :---: | :---: | :---: |
| Round 1 | 旧机 (`nightly-v0.34.0-a5`) | 6,144 | `temp=0.0` (greedy)，无 parser | **72.73%** (144/198) | 37 | - | 严重截断 |
| Round 2 | 旧机 (`nightly-v0.34.0-a5`) | 32,768 | `temp=0.0` (greedy)，无 parser | **82.32%** (163/198) | 16 | 19 撞 32K | Greedy 循环 + 截断 |
| Round 3 | `codex-177.5.28.1` (`56cf0fc756e7`) | 65,536 | `temp=1.0, top_p=0.95, top_k=20` + `--reasoning-parser qwen4` | **84.85%** (168/198) | 9 | 15 / 9 撞 64K | 仍剩 9 题超 64K |
| **Round 4** | **`codex-177.5.28.1` (`56cf0fc756e7`)** | **131,072** | **`temp=1.0, top_p=0.95, top_k=20` + `--reasoning-parser qwen4`** | **88.89%** (176/198) | **1** | 15 / 8（仅 2 题达 128K） | **✅ PASS (+1.99%)** |

---

## 6. A5 / Qwen4-35B-A3B 生产部署与开箱最佳实践沉淀

1. **图模式防卡死**：Ascend 950DT 在 `DP>1` 下必须配置 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`（`PIECEWISE` 会触发 `UB CQE error / ENDGRAPH_NOTIFY_WAIT`）。
2. **显存分配器必配**：必须设置 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`，否则 EP/PCP 会报 `rtsIpcMemGetExportKey execution failed`。
3. **思维链与高精度评测必配**：
   - 服务端开启 `--reasoning-parser qwen4`（新镜像 `56cf0fc756e7` 原生支持），确保 `reasoning_content` 与 `content` 严格分离；
   - Thinking Mode 采样严格使用 `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`（切忌使用 `temperature=0.0` greedy）；
   - 复杂推理场景建议配足 `--max-model-len 140000` 与 `max_out_len=131072`（128K），避免长思考链被硬截断。
4. **HCCL / NPU_IPC 权重更新**：双端必须对齐 `HCCL_OP_EXPANSION_MODE=AIV` 与 `HCCL_BUFFSIZE=1024`，低显存水位（`0.5`）下加 `--max-num-seqs 256` 避免超 Mamba cache blocks 上限；1M 长序列在 4 卡 `TP=4` 下建议 `--gpu-memory-utilization 0.75` 预留激活显存。
