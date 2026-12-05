# vLLM 与 SGLang IPC / NCCL / 分布式传输领域社区进展周报（2026-11-20 ~ 2026-11-27）

> **统计周期**：2026-11-20 10:30:00 ~ 2026-11-27 10:42:00（Asia/Shanghai，UTC+8）  
> **对应 UTC 时间戳**：`2026-11-20T02:30:00Z` ~ `2026-11-27T02:42:00Z`  
> **核验范围与数据来源**：基于 `vllm-project/vllm`（窗口内主干 481 次提交）与 `sgl-project/sglang`（窗口内主干 492 次提交）的 Git 裸仓记录、GitHub Search API（16 组关键词全维度检索）及重点条目正文的 REST API / 嵌套 HTML 解析交叉核验。  
> **技术拆分层级约定**：所有重点分析条目均严格拆分为**「传输机制（控制/传输层）」**与**「数据面优化（编码、融合、调度、稀疏化等）」**；所有性能与测试数据严格标注**【作者报告】**（Author-reported）或**【独立验证】**（Independently verified）。

---

## 核心执行摘要

1. **存储与单边 RDMA 权重分发体系成型**：vLLM 本期合入 `sparse_disk` 稀疏增量权重落盘后端（[#69112](https://github.com/vllm-project/vllm/pull/69112)）与单边 RDMA pull 权重同步后端 `Connex`（[#63805](https://github.com/vllm-project/vllm/pull/63805)），并同步抛出面向 RL 训练-推理异步容错的全局架构 RFC（[#69590](https://github.com/vllm-project/vllm/issues/69590)），将故障爆炸半径、独立追赶恢复与状态机对齐正式制度化。
2. **NVLink 跨域内存池（EGM / VMM）与 GPU 直写 RDMA 全面合流**：vLLM 连续合入跨引擎 Engram 共享池链路（[#67539](https://github.com/vllm-project/vllm/pull/67539)、[#68684](https://github.com/vllm-project/vllm/pull/68684)、[#68685](https://github.com/vllm-project/vllm/pull/68685)），同时实现 Grace EGM NVLink 访问与 GPU 端直接敲响 `mlx5` RDMA doorbell 的融合路由；SGLang 侧则合入 Mooncake Store 的 NVLink EGM 后端（[#51416](https://github.com/sgl-project/sglang/pull/51416)、[#52947](https://github.com/sgl-project/sglang/pull/52947)）以及 HiCache 统一 Engram 存储（[#46248](https://github.com/sgl-project/sglang/pull/46248)），并推动内置 `egm` L3 存储方案（[#52881](https://github.com/sgl-project/sglang/pull/52881)）。
3. **SGLang 弹性 EP 与 PD 统一传输层取得里程碑突破**：SGLang 合入基于 Mooncake `deactivate_ranks` 的 `elastic-ep` 运行时缩容机制（[#33111](https://github.com/sgl-project/sglang/pull/33111)），GB200 EP 32→16 停顿由冷重启 101s 降至 `0.74s`；PD 分离统一 `Transport` 抽象完成 `MooncakeTransport`（[#46460](https://github.com/sgl-project/sglang/pull/46460)）与 `MoriTransport`（[#47462](https://github.com/sgl-project/sglang/pull/47462)）合入，`NixlTransport`（[#46614](https://github.com/sgl-project/sglang/pull/46614)）与统一控制面（[#53217](https://github.com/sgl-project/sglang/pull/53217)）已进入评审与第三方验证阶段。
4. **高性能通信进入“生命周期安全与反直觉退步校准”深水区**：随着零拷贝 RDMA、异步 ZMQ 队列与跨机 IPC 普及，硬件高速写入与异步任务生命周期竞态集中暴露——vLLM [#60843](https://github.com/vllm-project/vllm/pull/60843) 修复了宿主钉扎 KV 零拷贝写入与未完成 MTP 核函数之间的内存踩踏竞态；SGLang [#53064](https://github.com/sgl-project/sglang/pull/53064) 修复了异步 ZMQ 发送尚未入队即移交 SHM/IPC 所有权引起的泄露与误释放；SGLang [#51146](https://github.com/sgl-project/sglang/pull/51146) 与 [#52236](https://github.com/sgl-project/sglang/pull/52236) 则分别针对 SM90 默认 AllReduce 融合负优化和 SM100 DeepEP 算子 SM 配额进行实证纠偏。

---

## 全局检索统计汇总（去重初筛全集口径）

本次检索共命中并去重 **592** 条历史/活跃记录（vLLM **332** 条，SGLang **260** 条）。经时间窗口核验，剔除 **7** 条 `merged_at` 早于 `2026-11-20 10:30 +08:00`（仅因后续关联提及或机器人操作上浮）的历史已合入 PR（vLLM 4 条、SGLang 3 条）后，**本期时间窗口内真实涉及的条目共计 585 条**：其中**实质活跃条目 440 条**（窗口内已合入 **119** 条），**无实质代码或方案更新的旧条目 145 条**。

| 技术分类 | 总活跃数 | vLLM 活跃数 | SGLang 活跃数 | 窗口内已合入 (merged) | 在审/草稿 (open/draft) | 已关闭未合入 (closed) | 本类无实质更新旧条目 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 一、CUDA / NPU IPC | 26 | 9 | 17 | 9 | 17 | 0 | 12 |
| 二、消息 IPC | 33 | 22 | 11 | 5 | 28 | 0 | 17 |
| 三、Dense NCCL | 42 | 13 | 29 | 19 | 22 | 1 | 18 |
| 四、Sparse NCCL | 54 | 26 | 28 | 14 | 40 | 0 | 27 |
| 五、NCCL M2N | 2 | 1 | 1 | 0 | 2 | 0 | 2 |
| 六、RDMA / WeightBridge / Connex | 272 | 158 | 114 | 67 | 183 | 22 | 68 |
| 七、sparse_disk | 11 | 7 | 4 | 5 | 5 | 1 | 1 |
| **合计（窗口内活跃 / 例行旧条目）** | **440** | **236** | **204** | **119（vLLM 67 / SGLang 52）** | **297** | **24** | **145（vLLM 92 / SGLang 53）** |

> **分类与交叉口径说明**：上表采用基于全集标签的主归属唯一计数（保证总和严丝合缝）。正文中部分具备跨层协同特性的条目（例如 vLLM [#68684](https://github.com/vllm-project/vllm/pull/68684) / [#67539](https://github.com/vllm-project/vllm/pull/67539) 横跨 NVLink IPC 与 GPU 直写 RDMA，vLLM [#68138](https://github.com/vllm-project/vllm/pull/68138) 主归 CUDA/NPU IPC 且关联 Sparse MLA 冷启死锁，SGLang [#51234](https://github.com/sgl-project/sglang/pull/51234) 主归 RDMA 且涉及异构 TP，vLLM [#69590](https://github.com/vllm-project/vllm/issues/69590) 按内容深耕于 `NCCL M2N` 章节展开），均会在对应段落显式标注交叉归属。

---

## 一、CUDA / NPU IPC（设备显存/句柄共享、VMM/EGM、P2P 内存直连）

### 1. 本类重点条目总览

| 项目 | 编号与链接 | 创建 / 更新时间 (UTC+8) | 当前状态 | 核心聚焦与技术归属 | 数据可信度 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| vLLM | [#68210](https://github.com/vllm-project/vllm/pull/68210) | 2026-11-18 01:53<br>2026-11-20 20:29 | `merged` | `preload daemon` 支持可选 `vmm_ipc` VMM 打包权重缓存后端 | 【作者报告】 |
| vLLM | [#69627](https://github.com/vllm-project/vllm/pull/69627) | 2026-11-24 17:48<br>2026-11-26 17:04 | `merged` | `preload daemon` 支持 Engram CPU Offloading 零拷贝共享 | 【作者报告】 |
| vLLM | [#68685](https://github.com/vllm-project/vllm/pull/68685) | 2026-11-19 19:54<br>2026-11-23 15:55 | `merged` | Engram NVLink 对等分片后端切至 Grace EGM 扩展主存 | 【作者报告】 |
| vLLM | [#68138](https://github.com/vllm-project/vllm/pull/68138) | 2026-11-17 18:54<br>2026-11-27 04:42 | `open` | KV 显存定额前先预留 FlashInfer PCIe IPC 工作区；复现 SM120 死锁 | 【作者报告】<br>【社区复现线索】 |
| SGLang | [#51416](https://github.com/sgl-project/sglang/pull/51416) | 2026-11-19 11:02<br>2026-11-25 06:40 | `merged` | Mooncake Store 支持跨节点 NVLink 域 EGM 内存池 | 【作者报告】 |
| SGLang | [#52947](https://github.com/sgl-project/sglang/pull/52947) | 2026-11-25 08:25<br>2026-11-25 11:05 | `merged` | 修复 `egm_numa_nodes` 探测异常时未平滑回退至 `"auto"` | 【作者报告】 |
| SGLang | [#52881](https://github.com/sgl-project/sglang/pull/52881) | 2026-11-25 00:09<br>2026-11-25 04:11 | `draft` | HiCache 内置 `egm` L3 存储后端（NVLink Fabric Handle 直写） | 【作者报告】 |
| SGLang | [#50910](https://github.com/sgl-project/sglang/pull/50910) | 2026-11-17 11:05<br>2026-11-26 00:46 | `open` | AMD 2-rank K/V-gather SP 以 device IPC 替代两次 NCCL 集合通信 | 【作者报告】 |
| SGLang | [#51274](https://github.com/sgl-project/sglang/pull/51274) | 2026-11-18 23:04<br>2026-11-21 17:57 | `open` | AMD MI355X Kimi-K3.1 DCP8 采用 AITER CustomAllreduce IPC 核交换 | 【作者报告】 |

### 2. 重点条目双层技术拆解与验证细节

- **vLLM [#68210](https://github.com/vllm-project/vllm/pull/68210) — `preload daemon` 引入 CUDA VMM IPC 后端**
  - **传输机制**：新增可选 `vmm_ipc` 权重缓存后端（默认仍保持 `torch_ipc`），通过 CUDA 虚拟内存管理（VMM）句柄与 `SCM_RIGHTS` 在 UNIX 域套接字传递 POSIX 文件描述符实现零拷贝跨进程映射，并支持张量粒度的引用计数生命周期管理与守护进程间无缝接力。
  - **数据面优化**：将多个逻辑张量存储打包合入受控粒度的共享 VMM 物理分配块中（例如 1 GiB packed VMM），大幅降低分配粒度对齐引起的碎片填充以及海量小张量 FD 导入次数，同时完整保留 tied weights 与视图 stride/offset 语义。
  - **测试与性能（【作者报告】，未见第三方独立验证）**：在 4×GB200（TP4、eager 模式）针对 Qwen3-235B-A22B 原型基准单轮对比中，VMM 分配次数降低 **84.6%**，平均 attach 延迟从 `5.952 s` 降至 `4.775 s`（**-19.78%**），伴随映射实体化开销增加 `+1.329 s`，每 rank 导出总量基本持平（`109.64 GiB vs 109.55 GiB`）；作者明确提示尚未带来稳定态吞吐或全局冷启动时间改善。

- **vLLM [#69627](https://github.com/vllm-project/vllm/pull/69627) — `preload daemon` 支持 Engram CPU Offload 共享**
  - **传输机制**：针对常驻 CPU 内存的超大表权重，通过 `memfd` 结合 `torch_ipc` / `vmm_ipc` 将冷权重直接挂载于常驻预处理守护进程，在热重启或并行实例拉起时免除重复 IO 与页表重分配。
  - **数据面优化**：将 Engram 模型的大型 PLE 嵌入表剥离出 GPU HBM，在热启动链路中直接以零拷贝只读映射方式挂接至新推理进程。
  - **测试与性能（【作者报告】，含 13 项单测通过）**：在 4×GB200 跑 `Qwen3.8-Flash-Next BF16`（128 个 PLE shards，约 `102.4 GB`）实测：单卡就绪占用 HBM 由 `92.89 GiB` 降至 `69.10 GiB`（整机共节省 **95.16 GiB**）；在常驻 daemon 支持下，权重热重启加载阶段仅耗 **2.23 s**（全 HTTP 服务就绪 `108.76 s`）。

- **vLLM [#68685](https://github.com/vllm-project/vllm/pull/68685) — Engram NVLink 对等分片接入 Grace EGM**（交叉关联第六类 [#67539](https://github.com/vllm-project/vllm/pull/67539)、[#68684](https://github.com/vllm-project/vllm/pull/68684)）
  - **传输机制**：依托 Grace Hopper / Grace Blackwell 架构的一致性 NVLink Extended GPU Memory（EGM）能力，将本应驻留在 NVLink 同域各 GPU HBM 上的对等 Engram 哈希分片迁移到各自对应的 CPU Host 内存池，仍经由 NVLink Fabric 进行硬件级对等读取。
  - **数据面优化**：将海量稀疏/低复用率嵌入式查找表从稀缺的 HBM 中彻底“置换”至大容量的系统主存池，不改变编码查找逻辑而直接释放 KV Cache 显存配额。
  - **测试与性能（【作者报告】，未见第三方复现）**：在 4×GB200 上实测迁出总计 **188.83 GiB** HBM（折合 **47.21 GiB/GPU**）；16K 上下文 `c=4` 服务场景下，EGM 方案 `P50 / P95` 延迟为 **553 / 719 ms**，略优于常规主机显式拷贝基线（`563 / 735 ms`）。

- **vLLM [#68138](https://github.com/vllm-project/vllm/pull/68138) — 显存定额前计入 PCIe IPC 工作区与 SM120 死锁曝光**
  - **传输机制**：调整 FlashInfer PCIe P2P IPC AllReduce 持久性工作区（IPC slab）及调优缓存的初始化时机，使其先于 KV Cache 容量 Profiling 阶段完成分配，避免 KV 缓冲将显存榨干后导致 IPC 工作区初始化阶段 `CUDA OOM`（修复 [#67521](https://github.com/vllm-project/vllm/issues/67521)），同时保留显式手动指定的 KV 字节配额不受干扰。
  - **数据面优化**：不修改通信载荷与归约算法，仅校准控制面的生命周期与显存预留顺序，并覆盖 `10/10` 回归模块单测。
  - **测试与社区交叉反馈（【作者报告】+【社区复现线索】）**：作者在 4×RTX PRO 6000 Blackwell 上实测，开启 `--gpu-memory-utilization 0.98` 时，`Qwen3-8B TP4` KV 预算从基线（必炸 OOM）的 `88.02 GiB` 精确校准至 `86.45 GiB` 并成功完成 CUDA Graph 捕获及解码；`200` 题 GSM8K 对比得分 `191/200`（基线 `190/200`）。**关键风险线索**：评论区 `@Lei-010` 在 `8×SM120 TP8` 挂载补丁实测时，发现当 Sparse MLA 调优表处于冷缓存空状态时，会引发启动死锁（600s 报错 NCCL Watchdog 超时或 3600s 仅 rank 0 卡在 `autotuner` 30 分钟不动），而紧邻其前的 `warmup_flashinfer_pcie_ipc_allreduce` 本身运行正常，作者 `@Super262` 已要求进一步在纯净 PR 分支复测确认。

- **SGLang [#51416](https://github.com/sgl-project/sglang/pull/51416) & [#52947](https://github.com/sgl-project/sglang/pull/52947)（已合入）与 [#52881](https://github.com/sgl-project/sglang/pull/52881)（草稿）— NVLink 域跨托盘 EGM 生态构建**
  - **传输机制**：[#51416](https://github.com/sgl-project/sglang/pull/51416) 让 `MooncakeStore` 改用配置字典重载（`setup(config: dict)`），开启 `enable_egm_store_pool`（强约束 `MOONCAKE_PROTOCOL=nvlink` 且检测 Mooncake 版本签名防止静默退化），利用 `cuMemCreate(..., CU_MEM_LOCATION_TYPE_HOST_NUMA, CU_MEM_HANDLE_TYPE_FABRIC)` 将跨 Tray 宿主机内存注册进 NVLink 域；随后 [#52947](https://github.com/sgl-project/sglang/pull/52947) 快速修补了老驱动或缺失 `cuda.bindings` 时未正确兜底回退 `"auto"` NUMA 节点分配的崩溃问题。草稿 [#52881](https://github.com/sgl-project/sglang/pull/52881) 则尝试跳过 RDMA/TransferEngine，直接内建 `egm` 作为 HiCache L3 存储后端，由独立的 `provider.py` 导出带心跳控制的 Fabric Handle，Prefill GPU 拷贝引擎直连读写空闲的 Decode 节点宿主机内存。
  - **数据面优化**：[#51416](https://github.com/sgl-project/sglang/pull/51416) 保持页面布局与字节零变换；[#52881](https://github.com/sgl-project/sglang/pull/52881) 在段内按池切分区块、支持 copy 合并并对每页附加 `CRC32` 写入/读取校验与失联熔断降级。
  - **测试与性能（【作者报告】）**：[#51416](https://github.com/sgl-project/sglang/pull/51416) 在 GB300 NVL72 双托盘功能跑通 L3 跨托盘命中（7,296 / 7,351 tokens），粗略 Python 计时跨托盘读速约 **97 GiB/s**（同时注明非正式基准）；[#52947](https://github.com/sgl-project/sglang/pull/52947) 通过 `56` 个 CPU 单测。

- **SGLang [#50910](https://github.com/sgl-project/sglang/pull/50910)（AMD Diffusion Device IPC）与 [#51274](https://github.com/sgl-project/sglang/pull/51274)（AMD Kimi-K3.1 DCP8 IPC）**
  - **传输机制**：[#50910](https://github.com/sgl-project/sglang/pull/50910) 在 2-rank ROCm 扩散模型 KV-gather SP 组内（`SGLANG_DIFFUSION_IPC_KV_GATHER`），用双缓冲本地显存 IPC 映射替代原本两次 `25 MB/rank` 的 RCCL `all_gather_into_tensor`，**仅保留一个 1-element `all_gather_into_tensor` 作为双流写后读的硬件定序栅栏**；同时采纳评审 `@wenkaidu` 的关键意见（修复单侧 IPC 初始化或 `_share` 失败时导致一组发 25MB 另一组发 1-element 的死锁），新增基于 CPU `gloo` 组的 `MIN` 全归约共识表决，并已于 11-25 获 `LGTM`。[#51274](https://github.com/sgl-project/sglang/pull/51274) 则为 gfx950（MI355X）Kimi-K3.1 DCP8 注意力阶段增加可选的 `SGLANG_ENABLE_ROCM_DCP_IPC_A2A`，直接复用 AITER `CustomAllreduce` IPC 缓冲区单核交换 partial 结果与 LSE，取代先打包再 RCCL `all_to_all_single`。
  - **数据面优化**：[#50910](https://github.com/sgl-project/sglang/pull/50910) 采用双缓冲 staging 避免覆写尚未读取的槽位；[#51274](https://github.com/sgl-project/sglang/pull/51274) 还联动调低了 MoE row-sharded tail 的激活阈值（`4096 → 128`），使解码与 DFLASH 验证批次也能按 `1/8` 行切分并行。
  - **测试与性能（【作者报告】）**：[#50910](https://github.com/sgl-project/sglang/pull/50910) 指出 `gfx1250` 单片拷贝仅 `9.8 µs` 而 25 MB RCCL 需 `446 µs`，2-step FLUX.2 中 RCCL 原占 18.5% GPU 时间；[#51274](https://github.com/sgl-project/sglang/pull/51274) 在 `8×MI355X` CUDA Graph 回放微基准中，IPC exchange + combine 在 435/750 行下分别从 `68.8 / 104.0 µs` 降至 `53.0 / 80.2 µs`（**-23%**），与传统路径在单测中逐比特等价；端到端开启两项旋钮时，`c=64` 解码步时从 `66.3–66.6 ms` 降至 `63.0 ms`（**-5.2%**，不过作者诚实标注 IPC 本身约 0.4ms 收益在端到端已淹没于启动波动误差内），GSM8K 精度 `97.50%` 落在基线波动区间（`97.42% / 97.73%`）。

---

## 二、消息 IPC（控制面/跨进程消息通信：ZMQ、UDS、SHM 队列、Multiprocessing）

### 1. 本类重点条目总览

| 项目 | 编号与链接 | 创建 / 更新时间 (UTC+8) | 当前状态 | 核心聚焦与技术归属 | 数据可信度 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| vLLM | [#67945](https://github.com/vllm-project/vllm/pull/67945) | 2026-11-16 22:21<br>2026-11-26 16:16 | `merged` | Rust Frontend 隔离单 peer ZMQ `Codec`/`Network` 异常防止事件循环崩溃 | 【作者报告】 |
| vLLM | [#70054](https://github.com/vllm-project/vllm/issues/70054)<br>[#70120](https://github.com/vllm-project/vllm/pull/70120) | 2026-11-26 14:27<br>2026-11-26 18:26 | `open` | 修复 `vllm-rs` 无界 ZMQ 队列阻塞时 `/health` 假活问题；加 30s 超时与 503 降级 | 【作者报告】 |
| vLLM | [#69672](https://github.com/vllm-project/vllm/pull/69672) | 2026-11-24 22:02<br>2026-11-25 04:21 | `open` | 将 `prompt_embeds` 从 ZMQ msgpack 切换至 EngineCore NUMA 节点 `torch_shm` | 【作者报告】 |
| vLLM | [#63822](https://github.com/vllm-project/vllm/pull/63822) | 2026-10-27 03:45<br>2026-11-27 00:26 | `open` | `ShmTensorArena` 按需 8 MiB 前缀锁页与最优适配复用 + `EncoderCache` O(1) 紧缩 | 【作者报告】 |
| vLLM | [#69493](https://github.com/vllm-project/vllm/pull/69493) | 2026-11-24 06:47<br>2026-11-24 12:30 | `draft` | Linux 可选 `zygote` 多进程预热与 `SO_PEERCRED` UDS 派发机制 | 【作者报告】 |
| vLLM | [#69495](https://github.com/vllm-project/vllm/pull/69495) | 2026-11-24 06:59<br>2026-11-25 04:52 | `draft` | 消除 DP 空步 `1 ms` 锁步睡眠与零负载 `execute_model` 冗余 RPC | 【作者报告】 |
| vLLM | [#68614](https://github.com/vllm-project/vllm/pull/68614) | 2026-11-19 15:39<br>2026-11-25 12:46 | `merged` | PP 跳过空步延迟限制持续接纳请求，按积压量自适应调节 Prefill 微批 | 仅主干合入验证 |
| SGLang | [#53064](https://github.com/sgl-project/sglang/pull/53064) | 2026-11-25 14:40<br>2026-11-26 17:19 | `merged` | 修复异步 ZMQ `sock_send` 尚未入队前提前移交 SHM / CUDA IPC/VMM 所有权缺陷 | 【作者报告】 |
| SGLang | [#53309](https://github.com/sgl-project/sglang/issues/53309)<br>[#53445](https://github.com/sgl-project/sglang/pull/53445) | 2026-11-26 16:44<br>2026-11-27 07:35 | `open` | 修复 K8s 同机多 Pod 共享 `/dev/shm` 但独立 netns 导致 `shm_broadcast` 挂死 | 【作者报告】 |

### 2. 重点条目双层技术拆解与验证细节

- **vLLM [#67945](https://github.com/vllm-project/vllm/pull/67945) 与 [#70054](https://github.com/vllm-project/vllm/issues/70054) / [#70120](https://github.com/vllm-project/vllm/pull/70120) — Rust 前端 ZMQ 控制面故障隔离与背压降级**
  - **传输机制**：[#67945](https://github.com/vllm-project/vllm/pull/67945) 重构了 `vllm-rs` 前端 ZMQ `PULL/XSUB` 事件循环对单个对等节点 `Codec` 损坏或 `Network` 异常的处理，从“整环抛出异常中止”转为单连接容错恢复。随后 [#70054](https://github.com/vllm-project/vllm/issues/70054) 暴露当后端 EngineCore 失联导致无界 ZMQ `SEND` 阻塞时，`/health` 仍误报 200 OK；[#70120](https://github.com/vllm-project/vllm/pull/70120) 为此增加了受控发送超时（`VLLM_RS_ENGINE_SEND_TIMEOUT_SECS`，默认 30s），超时后自动触发 `close_registries` 并使健康探针快速降级至 `503 Service Unavailable`。
  - **数据面优化**：无载荷变更；[#70120](https://github.com/vllm-project/vllm/pull/70120) 已通过 `cargo test` 全部 `183` 项测试（【作者报告】）。

- **vLLM [#69672](https://github.com/vllm-project/vllm/pull/69672) & [#63822](https://github.com/vllm-project/vllm/pull/63822) — 大张量跨进程 SHM 队列与 Arena 内存压降**
  - **传输机制**：[#69672](https://github.com/vllm-project/vllm/pull/69672) 将纯文本大模型 `prompt_embeds`（此前被排除在多模态标志外而走 `msgpack` over ZMQ 跨进程全量序列化拷贝）正式接入 `--mm-tensor-ipc torch_shm`，改为将张量放入分配于 EngineCore 所在 NUMA 节点的共享内存并通过 `torch.multiprocessing` 队列仅传递轻量句柄（同时剥离 `requires_grad` 防止 Feeder 线程 pickle 挂死，并在渲染器线程池完成拼接）。[#63822](https://github.com/vllm-project/vllm/pull/63822) 则针对 EngineCore 向 Worker 广播的 `ShmTensorArena` 优化所有权与注册策略：不再预锁死整块 `2 GiB` 共享区，而是仅以 `8 MiB` 粒度对齐锁页实际使用的前缀，并以写端 **best-fit** 槽位选择取代轮询；若 CUDA 注册失败则自动清除错误并降级为零拷贝分页视图。
  - **数据面优化**：[#63822](https://github.com/vllm-project/vllm/pull/63822) 同步优化了 GPU 端 `EncoderCache`，新增 `_storage_groups` / `_hash_to_storage` O(1) 索引跟踪共享存储，仅在可回收空间大于复制成本时使用 `torch._foreach_clone` 进行原子化紧缩，附带 OOM 回滚且与外挂 ECConnector 保持零拷贝兼容。
  - **测试与性能（【作者报告】，未见第三方独立基准）**：
    - [#69672](https://github.com/vllm-project/vllm/pull/69672) 在 `4×RTX A6000 TP4` 上传递 `262k` 行（约 `2.1 GB` bf16）对话 `prompt_embeds`，前端到 EngineCore 端到端传递时间从 `1.47 s` 降至 **0.22 s**（聊天场景 `1.21 s → 0.27 s`，提速 **4.4×**）；同时指出若不绑定 EngineCore NUMA 节点，在 TP4 下 `torch_shm` 反慢于 msgpack，后续拟做预缺页槽位池进一步省去每请求 `0.23 s/GB` 的分配销毁耗时。
    - [#63822](https://github.com/vllm-project/vllm/pull/63822) 在 H200 `Qwen3-VL-4B TP2` 混合多分辨率测试中，进程树 CPU PSS 从 `6.898 GiB` 降至 **4.858 GiB**（**-29.6%**），每个读取端锁页容量从 `2,048 MiB`（占满 8 槽）压降至 **24 MiB**（1 槽，**-98.8%**），墙钟耗时减少 **20.7%**（`3.58 → 2.84 s`），`EncoderCache` GPU 占用节省 `45 MiB`，`59` 项单元测试及 `94/94` greedy 一致性通过。

- **vLLM [#69493](https://github.com/vllm-project/vllm/pull/69493) — Linux 可选 `zygote` 进程孵化与 UDS 控制通道**
  - **传输机制**：新增 `VLLM_WORKER_MULTIPROC_METHOD=zygote`，在 CLI 启动最早期（单线程、无 CUDA 驱动初始化状态下，依赖 [#69492](https://github.com/vllm-project/vllm/pull/69492) 延迟编译）拉起纯净的 `zygote` 守护进程，预加载 `engine.core` / `gpu_worker` / `model_runner` 并执行 `gc.freeze()`，通过带 `SO_PEERCRED` 权限校验的 Unix Domain Socket 响应 EngineCore 与 GPU Worker 的极速 `os.fork()` 请求（子进程内部完成独立 NUMA 绑核及显存策略设置，创建者遭遇 `SIGKILL` 失活时通过 liveness pipe EOF 在 `10s` 内自动收割孤儿进程树，含完整 `_fork_hazard()` 回退 `spawn` 守卫）。
  - **数据面优化**：非推理数据面改动，意在消除多进程树逐级 `spawn` 重复 `import torch/vllm` 带来的 CPU 与启动延迟。
  - **测试与性能（【作者报告】）**：在 `2×NVIDIA B300`（`PyTorch 2.16.0.dev`）TP2 热重启测试中，`Qwen3-32B` 首 token 耗时中位数节省 **-10.68 s**（`61.89 → 51.21 s`），`Qwen3-30B-A3B-FP8` 节省 **-10.10 s**（`68.55 → 58.45 s`），10/10 `SIGINT` 与 4/4 创建端 `SIGKILL` 压测均实现 `0` 残留僵尸进程与 GPU 泄露。

- **vLLM [#69495](https://github.com/vllm-project/vllm/pull/69495) & [#68614](https://github.com/vllm-project/vllm/pull/68614) — DP/PP 控制环与空批 RPC 剪枝**
  - **传输机制与调度优化**：[#69495](https://github.com/vllm-project/vllm/pull/69495) 移除 `DPEngineCoreProc` 在执行 `execute_dummy_batch()` 之前多余的 `1 ms` GIL 退让睡眠（该睡眠会直接拖慢跨 rank `dispatch_cg_and_sync_dp()` 导致全体 DP 对等节点锁步空等 1ms），并跳过无状态变更时的 `0-token execute_model` 空转 IPC 广播（目前为 `draft`，预检查通过、GPU 实测待跑）。[#68614](https://github.com/vllm-project/vllm/pull/68614)（已合入）则允许流水线并行（PP）在越过空闲空步后立即准入新请求，并依据队列积压动态定长切分 Prefill 微批。

- **SGLang [#53064](https://github.com/sgl-project/sglang/pull/53064)（已合入）与 [#53309](https://github.com/sgl-project/sglang/issues/53309) / [#53445](https://github.com/sgl-project/sglang/pull/53445) — 异步 IPC 所有权边界与多容器 NetNS 隔离修复**
  - **传输机制**：
    - [#53064](https://github.com/sgl-project/sglang/pull/53064) 彻底根治了异步 ZMQ 队列中一个极其隐蔽的所有权竞态：先前在调用非阻塞 `sock_send` 提交共享内存多模态特征时，发送函数会立即将 POSIX SHM / CUDA IPC / CUDA VMM 句柄的释放权移交给异步协程；一旦 `sock_send` 在实际入队前发生失败或队列取消，控制层便无法回滚且失去资源引用，进而造成共享内存长期泄露或误 `unlink`。新补丁强制仅在成功入队后才移交所有权，失败分支即时就地回收，并将 `mm_utils` 改造为按确定名称安全卸载。
    - [#53309](https://github.com/sgl-project/sglang/issues/53309) 报告了 Kubernetes 上同一宿主机内两个不同 Pod 挂载共享 `/dev/shm` 但启用独立网络命名空间（`hostNetwork: false`）时，SGLang 仅依据共享内存可见性判定为同节点而启用 `shm_broadcast` 的 `127.0.0.1` 回环通知端口，造成两台 Pod 在 `Init parallel begin` 处永远挂死；[#53445](https://github.com/sgl-project/sglang/pull/53445)（PR 新增于 11-27 07:35）增加 `/proc/self/ns/net` 的 inode 比对，跨网络命名空间时准确切换至远端读取路径。

---

## 三、Dense NCCL（常规全量集合通信、通信组管理、Overlap、Custom AllReduce）

### 1. 本类重点条目总览

| 项目 | 编号与链接 | 创建 / 更新时间 (UTC+8) | 当前状态 | 核心聚焦与技术归属 | 数据可信度 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| vLLM | [#69001](https://github.com/vllm-project/vllm/pull/69001) | 2026-11-21 00:43<br>2026-11-24 05:59 | `merged` | Hopper 上 GLM-5.3-Flash 启用 fused AllReduce + mHC + RMSNorm | 【作者标题声明】<br>（缺正文详表） |
| vLLM | [#68770](https://github.com/vllm-project/vllm/pull/68770)<br>[#69780](https://github.com/vllm-project/vllm/pull/69780) | 2026-11-20 01:33<br>2026-11-26 20:06 | `merged` | HY4 Flash `hy_v4_ihc_kernels` iHC 边界集合融合与投影算子融合 | 仅主干合入验证 |
| SGLang | [#51146](https://github.com/sgl-project/sglang/pull/51146) | 2026-11-18 11:19<br>2026-11-26 17:01 | `open` | 停止 SM90 默认启用 FlashInfer AllReduce Fusion，实证 4%~8% 退步 | 【作者报告】 |
| SGLang | [#52963](https://github.com/sgl-project/sglang/pull/52963) | 2026-11-25 09:29<br>2026-11-25 16:40 | `open` | `SGLANG_PYNCCL_OUTSIDE_GRAPHS=1` 复用 PyNccl 消除重复通信器显存 | 【作者报告】 |
| SGLang | [#53196](https://github.com/sgl-project/sglang/pull/53196) | 2026-11-26 08:51<br>2026-11-26 09:44 | `merged` | Kimi-K3 启用 2-rank DCP2 注意力组专用 SP Collective | 【作者报告】 |
| SGLang | [#53187](https://github.com/sgl-project/sglang/pull/53187) | 2026-11-26 07:32<br>2026-11-26 08:06 | `merged` | Kimi-K3 伴随式 reduce-scatter 限制至 8 block 避免抢占 SM 资源 | 【作者报告】 |
| SGLang | [#51656](https://github.com/sgl-project/sglang/pull/51656) | 2026-11-20 07:51<br>2026-11-20 17:28 | `merged` | Kimi-K3 LayerNorm SP Prefill 引入 Multicast 多播集合通信 | 仅主干合入验证 |
| SGLang | [#53212](https://github.com/sgl-project/sglang/pull/53212) | 2026-11-26 10:19<br>2026-11-27 09:37 | `merged` | 修复 Kimi-K3 在 `PP > 1` 且末级无嵌入层时错误触发 SP 退出 gather | 仅主干合入验证 |
| SGLang | [#52197](https://github.com/sgl-project/sglang/pull/52197) | 2026-11-22 10:45<br>2026-11-25 04:50 | `open` | AsyncPP 2/9：Torch Profiler 停止前排空未完成异步 Gloo sends | 【作者报告】+<br>**【独立验证】** |

### 2. 重点条目双层技术拆解与验证细节

- **SGLang [#51146](https://github.com/sgl-project/sglang/pull/51146) — 停止在 Hopper (SM90) 上默认启用 FlashInfer AllReduce Fusion**
  - **传输机制**：取消 SM90 架构默认自动开启 FlashInfer AllReduce Fusion，改回显式控制与标准自定义/PyNccl 通信路径。
  - **数据面优化**：避免在 SM90 不适配的拓扑或中小批下强行将 AllReduce 与 RMSNorm/残差融合导致反增通信同步或 SM 争抢 Overhead。
  - **测试与性能（【作者报告】，未见第三方独立对比）**：实测 `8×H200 TP8` 运行 `DeepSeek-V3.1`（`c=64`）时，默认开启融合反而比关闭**慢 8.2%**；运行 `Qwen3.6-35B-A3B`（`c=1~4`）开启融合**慢 4.4%~4.9%**，直接促成本次默认开关回退。

- **SGLang [#52963](https://github.com/sgl-project/sglang/pull/52963) — 复用 PyNccl 通信器避免双倍 NCCL/RCCL 显存膨胀**
  - **传输机制**：剖析当前 SGLang 初始化时先建立 `PyNccl` 通信器专供 CUDA Graph 捕获期使用，图外即停用；而在首次 Prefill logits all-gather 或 sampler 语法掩码同步等图外 eager 集合操作时，`torch.distributed` 会在同一批秩组内**懒初始化第二个完整的 NCCL/RCCL 通信器**（且发生在 KV Cache 预留完毕之后，直接吞噬宝贵激活显存）。本 PR 新增 `SGLANG_PYNCCL_OUTSIDE_GRAPHS=1` 让图外可携带指针（排除 FP8/bool 与非连续张量）的集合操作统一留在 `PyNccl` 通道上，并添加滞后通信器告警守卫 `warn_on_device_group_nccl_comms`。
  - **数据面优化**：仅改变通信器路由不改动算子计算内容；要求非连续视图或特殊 dtype 回退至原通道避免原始指针越界。
  - **测试与性能（【作者报告】，未见第三方独立测试）**：在 AMD 平台上节省效果尤为突出：`MI455X TP4` 峰值显存直降 **9.7 GB / GPU**（可用于扩充 KV Cache 预算），`MI355X TP4` 节省 `1.2~1.9 GiB / GPU`，`MI355X TP2` 节省 `0.52 GiB / GPU`，GSM8K 与延迟持平无退步。

- **SGLang [#53196](https://github.com/sgl-project/sglang/pull/53196)、[#53187](https://github.com/sgl-project/sglang/pull/53187)、[#51656](https://github.com/sgl-project/sglang/pull/51656) 与 [#53212](https://github.com/sgl-project/sglang/pull/53212) — Kimi-K3 SP 集合通信精细化调优**
  - **传输机制与数据面协同**：SGLang 在本周集中向主干合入 4 项 Kimi-K3 序列并行（SP）通信改进：
    1. [#53196](https://github.com/sgl-project/sglang/pull/53196) 针对 `2-rank`（DCP2）注意力通信组启用专用 `k3_sp_collective` 配置（含 GB300 调优参数），在 `16×GB300` 上将解码单步延迟分别从 `70.7 → 67.7 ms` 和 `77.9 → 73.2 ms`（【作者报告】）；
    2. [#53187](https://github.com/sgl-project/sglang/pull/53187) 发现在伴随流（side-stream）发起的 SP reduce-scatter 若占满过多 CTA block，会严重阻塞主流上需全卡协同的 `204 SM cooperative routing` 核函数，遂将其收缩至 **8 个 block**，使 `VR200` 冷启动 Prefill 提速 **6.5%~7.1%**（【作者报告】）；
    3. [#51656](https://github.com/sgl-project/sglang/pull/51656) 在 LayerNorm 序列并行预填充中启用 NVLink Multicast 多播集合通信降低带宽拥塞；
    4. [#53212](https://github.com/sgl-project/sglang/pull/53212) 修复 Kimi-K3 在 `PP > 1` 且最末流水线级不包含词嵌入参数时多发 SP 退出阶段 gather 造成张量维度报错或挂死的 bug。
  - **vLLM 同类对比（已合入）**：vLLM 本期亦合入 [#69001](https://github.com/vllm-project/vllm/pull/69001)（Hopper 上为 GLM-5.3-Flash 启用 fused all-reduce + mHC + RMSNorm，作者在 PR 标题报告端到端吞吐 **+8.7%**）以及 [#68770](https://github.com/vllm-project/vllm/pull/68770) / [#69780](https://github.com/vllm-project/vllm/pull/69780)（HY4 Flash iHC 边界通信算子与投影融合）。

- **SGLang [#52197](https://github.com/sgl-project/sglang/pull/52197) — AsyncPP 2/9：Gloo 异步发送窗与 Profiler 堆损坏修复**
  - **传输机制**：在异步流水线并行（AsyncPP，9 部曲规划中的第 2/9）中，`PPSyncSendWindow` 会保留至多 `pp_size + pp_async_batch_depth` 轮未等待（un-waited）的 Gloo `send_object` 异步发送；当 Torch Profiler 在窗口排空前调用 `stop()` 并释放事件槽时，晚到达的异步发送完成回调向已释放堆内存写入 `RecordFunction` 元数据引发 glibc abort / segfault。本 PR 强制在停止 Profiler 前显式等待当前所有在途 Gloo 发送。
  - **数据面优化**：不修改激活传输载荷，扫除 AsyncPP 后续将激活迁移至 CUDA VMM FABRIC 推式拷贝引擎环（第 7/9 PR 规划）的性能分析观测障碍。
  - **测试与验证（【作者报告】+【独立验证】）**：除了作者在 CPU Gloo 上证实 `126` 个在途发送下停止 Profiler 时 `12/16` 次复现堆崩溃、而修补后 `15/15` 通过之外，社区成员 `@QNan0513` **在 `8×B300`（Qwen3-32B-FP8，PD 分离 Prefill PP4 + HiCache）进行了独立对照复现**：在 `--pp-async-batch-depth 28`（32 轮窗口）下各触发 16 次动态 `/start_profile`~`/stop_profile`，主干 `main` 在第 2 次抓取后立刻发生 stage token 错位崩溃（PP1 收到 `1,456` token 状态却预期 `3,184` token，造成 7 个在途请求失败），而本 PR 全程 `16` 轮抓取 `0` 崩溃安全完成（`9,442 / 0` 请求）。

---

## 四、Sparse NCCL（稀疏集合通信、MoE All-to-All / EP Dispatch & Combine、DeepEP）

### 1. 本类重点条目总览

| 项目 | 编号与链接 | 创建 / 更新时间 (UTC+8) | 当前状态 | 核心聚焦与技术归属 | 数据可信度 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| vLLM | [#66027](https://github.com/vllm-project/vllm/pull/66027) | 2026-11-06 11:12<br>2026-11-25 11:45 | `merged` | Sparse MLA DCP CuTe DSL A2A LSE reduce 与 ShardQ（Kimi K3.1 6/6） | 【作者报告】 |
| vLLM | [#68074](https://github.com/vllm-project/vllm/pull/68074) | 2026-11-17 11:56<br>2026-11-26 16:51 | `merged` | 将 DeepSeek V3.2 注意力序列并行（SP）与 ShardQ 解耦 | 仅主干合入验证 |
| vLLM | [#70004](https://github.com/vllm-project/vllm/pull/70004) | 2026-11-26 06:56<br>2026-11-27 04:10 | `merged` | ROCm HY4 适配 `fp8_ds_mla` + ShardQ + iHC 序列并行测试收口 | 仅主干合入验证 |
| vLLM | [#68366](https://github.com/vllm-project/vllm/pull/68366) | 2026-11-18 18:02<br>2026-11-26 20:34 | `open` | B300 DeepSeek-V4.1-Flash DEP2/4/8 特化 dispatch 与 owner 归还融合 | 【作者报告】 |
| vLLM | [#67014](https://github.com/vllm-project/vllm/pull/67014) | 2026-11-11 17:53<br>2026-11-24 19:21 | `open` | DeepEP 低延迟 dispatch 支持可选 MXFP8 传输端即席量化 | 【作者报告】 |
| vLLM | [#68606](https://github.com/vllm-project/vllm/pull/68606) | 2026-11-19 15:02<br>2026-11-26 19:27 | `draft` | 异步 EPLB 负载均衡策略迁出主进程至常驻 CPU 子进程摆脱 GIL | 【作者报告】 |
| vLLM | [#65128](https://github.com/vllm-project/vllm/pull/65128) | 2026-11-02 17:09<br>2026-11-26 20:42 | `draft` | ROCm MI355X 上 MoRI EPv2（原生与 SDMA AsyncLL）支持 DBO 双批重叠 | 【作者报告】 |
| SGLang | [#33111](https://github.com/sgl-project/sglang/pull/33111) | 2026-08-01 04:03<br>2026-11-27 09:27 | `merged` | `elastic-ep` 通过 Mooncake `deactivate_ranks` 实现 EP 运行时无冷启缩容 | 【作者报告】 |
| SGLang | [#52236](https://github.com/sgl-project/sglang/pull/52236) | 2026-11-22 14:39<br>2026-11-27 09:39 | `open` | SM100 8×B200 DeepEP normal dispatch/combine 由 20 SM 调优至 64 SM | 【作者报告】 |
| SGLang | [#53024](https://github.com/sgl-project/sglang/pull/53024) | 2026-11-25 13:25<br>2026-11-25 16:42 | `merged` | NVIDIA DSA 支持 `DCP=2/4` 分组下的分布式 top-k merge | 仅主干合入验证 |
| SGLang | [#53050](https://github.com/sgl-project/sglang/pull/53050) | 2026-11-25 14:57<br>2026-11-25 17:59 | `merged` | Kimi-K3.1 支持在线 EPLB 专家动态重分布（含 8×GB300 实测） | 【作者报告】 |
| SGLang | [#47633](https://github.com/sgl-project/sglang/pull/47633) | 2026-10-31 17:20<br>2026-11-25 07:38 | `open` | MiniMax-M3.1 NVFP4 DeepEP 低延迟 FP4 dispatch + CuteDSL 融合核 | 【作者报告】 |

### 2. 重点条目双层技术拆解与验证细节

- **SGLang [#33111](https://github.com/sgl-project/sglang/pull/33111) — `elastic-ep` 运行时主动退服缩容落地主干**
  - **传输机制**：区别于以往节点下线需推倒整组重拉 NCCL 通信器，引入显式控制面状态机与 `active_ranks` 掩码，由留存节点主动调用 `mooncake.pg.deactivate_ranks` 在运行中平稳摘除退役 EP rank，同时利用 `--elastic-ep-reuse-cuda-graph` 避免反复销毁/重捕获 CUDA 图。
  - **数据面优化**：将原本随全网静态 `ep_size` 绑定的专家路由表与全局权重/中间缓冲与活动秩列表联动重映射，保持非退役节点计算图与内存池原地连续。
  - **测试与性能（【作者报告】，在 NVIDIA 内部集群运行）**：在 `GB200` `EP 32 → 16`（8 节点缩至 4 节点）测试中，业务停顿时间从传统冷重启的 `101 s` 暴降至 **0.74 s**（缩减 **136×**，完整重配置总历时 `13.9 s`）；`H100 EP 4 → 3` 下 `P50 ITL` 保持 `8.9 ms`、峰值瞬时停顿仅 **13 ms**、`4.1 s` 完成全组收敛。`41-lane` 压测 `340` 次迭代无重试通过，并包含 `61` 项 CPU CI 单测。

- **vLLM [#66027](https://github.com/vllm-project/vllm/pull/66027)、[#68074](https://github.com/vllm-project/vllm/pull/68074) & SGLang [#53024](https://github.com/sgl-project/sglang/pull/53024) — Sparse MLA DCP 跨节点交换与合并**
  - **传输机制与数据面优化**：vLLM [#66027](https://github.com/vllm-project/vllm/pull/66027) 完成 Kimi K3.1 `DCP 6/6` 收官拼图，利用 `CuTe DSL A2A reduce` 将原先需要 4 次核函数启动的 LSE 归约与合并压减为 2 次，并落地 `DCP ShardQ`；vLLM [#68074](https://github.com/vllm-project/vllm/pull/68074) 与 [#70004](https://github.com/vllm-project/vllm/pull/70004) 分别在 DeepSeek V3.2 与 ROCm HY4 侧解耦 SP 与 ShardQ 约束及补全多 Sink 同步；SGLang [#53024](https://github.com/sgl-project/sglang/pull/53024) 将原先受限的 DSA DCP top-k merge 扩展至 `DCP=2` 和 `DCP=4` 分组。
  - **测试与性能（【作者报告】）**：vLLM [#66027](https://github.com/vllm-project/vllm/pull/66027) 在 `B300 TP8/DCP8` `108k` 长上下文场景下，中位 TTFT 从 `6.782 s` 降至 **4.913 s**（**-27.6%**，加速比 **1.380×**）。

- **vLLM [#68366](https://github.com/vllm-project/vllm/pull/68366) — B300 DeepSeek-V4.1-Flash DEP2/4/8 特化调度与通信融合**
  - **传输机制**：仅针对单机 NVLink 域内 `TP1, DP=EP=2/4/8`（通过 `--additional-config '{"decode_backend":"latency_specialized_dep"}'` 启用），不改造底层通信原语而重构**控制与通信接力归属**：路由与量化内核将结果直接写入 dispatch 通信区，而专家完成收尾核函数（finalize）直接将输出写回每个请求真正所属的 owner rank 缓冲。
  - **数据面优化**：将“路由→量化→dispatch”及“专家归还→归约→局部共享专家输出→mHC 残差”合并入少数大粒度融合核函数，支持 DEP2/4 至高 128 填充行/卡、DEP8 至高 384 填充行/卡的 FULL CUDA Graph 执行（W13/W2 仍沿用官方 TRTLLM 核）。
  - **测试与性能（【作者报告】，含可离线重算的原始日志验证脚本，暂缺外部独立运行）**：
    - 同构解码：DEP8 在 `16` 总并发下步时从 `11.44 ms` 降至 **8.43 ms**（**-26.3%**）；并发扩至 `64 ~ 512` 时 DEP8 吞吐提升 `5.9% ~ 14.7%`（`56,173 → 59,684 tok/s`）。
    - **PD 分离端到端（`6×B300`：P=DEP2 eager，D=DEP4 FULL-graph，经 NIXL pull 连接）**：全量 1,319 题 5-shot GSM8K（固定 2,048 输出）总耗时由 `230.76 s` 降至 **206.43 s**（**-10.54%**），输出吞吐从 `11,706` 升至 **13,086 tok/s**（**+11.79%**）。并额外完成 NIXL push、SimpleCPU、Tiering、MultiConnector 兼容性与 `5,327` 题配对精度校验（GPQA 91.16% vs 90.69%、AIME 2025 99.38% vs 99.17%、RULER 100%）。

- **SGLang [#52236](https://github.com/sgl-project/sglang/pull/52236) — SM100 8×B200 DeepEP 通信 SM 配额调优**
  - **传输机制**：保持 `DeepEP normal dispatch/combine` 协议不变，将 SM100 单机 8×B200 默认分配给通信算子的 SM 数量由保守的 `20 SM` 上调至 **64 SM**。
  - **数据面优化**：在排除 CUDA 事件句柄回收延迟与连续分桶带来的微基准噪声后，释放充足 SM 给纯 NVLink All-to-All 流水搬运，缓解重通信层卡顿。
  - **测试与性能（【作者报告】，严格 4-run A1/B1/A2/B2 交叉对照验证噪声仅 0.03%~0.54%）**：GLM-5.3 端到端吞吐从 `3,120.86` 升至 **3,459.00 tok/s/GPU**（**+10.83%**），`TTFT P90` 从 `8.51 s` 压低至 **6.18 s**（**-27.41%**）。

- **vLLM [#67014](https://github.com/vllm-project/vllm/pull/67014) & SGLang [#47633](https://github.com/sgl-project/sglang/pull/47633) — 低延迟 DeepEP 的在线 FP8 / NVFP4 传输压缩**
  - **传输机制**：两者共享相同的底层通信减负思路——利用支持硬件在线量化发送的 DeepEP 低延迟通道，将原先在网路/NVLink 上穿梭的 `2 * hidden` 字节 BF16 激活压缩至亚 8 比特甚至 4 比特载荷；其中 vLLM [#67014](https://github.com/vllm-project/vllm/pull/67014) 新增 `VLLM_DEEPEPLL_MXFP8_DISPATCH`（每 token 传 `hidden + hidden/32` 字节，需 `hybrid-ep` 补丁），SGLang [#47633](https://github.com/sgl-project/sglang/pull/47633) 在 MiniMax-M3.1 NVFP4 上对接 `Buffer.low_latency_dispatch_fp4`。
  - **数据面优化**：接收端直接消费量化块及随路缩放因子，省去接收侧重量化：[#67014](https://github.com/vllm-project/vllm/pull/67014) 直接喂给 `FlashInferCuteDSLBatchedExperts`；[#47633](https://github.com/sgl-project/sglang/pull/47633) 在 `flashinfer_cutedsl_moe_masked` epilogue 内融合 clamped SwiGLU 与 NVFP4 输出再量化，彻底消除中间 BF16 往返读写。
  - **测试与性能（【作者报告】）**：[#67014](https://github.com/vllm-project/vllm/pull/67014) 在 `4×GB200` `Qwen3-30B-A3B MXFP8` 实测实现与 BF16 dispatch 逐比特等价（bit-identical），在并发 16/64/256 下中位 TPOT 降低 **2.5%~3.7%**，GSM8K 无损。

- **EPLB 与重叠路径演进：vLLM [#68606](https://github.com/vllm-project/vllm/pull/68606)、[#65128](https://github.com/vllm-project/vllm/pull/65128) 与 SGLang [#53050](https://github.com/sgl-project/sglang/pull/53050)**
  - **传输机制与数据面优化**：vLLM [#68606](https://github.com/vllm-project/vllm/pull/68606) 保留原有 D2H 统计收集与 GPU 权重迁移路径，仅将最耗 CPU 算力的**异步 EPLB 决策规划迁至单 worker 绑定的常驻 CPU 子进程**中彻底绕开 Python GIL，在 H20 上将 `DeepSeek-V4.1-Flash` 固定到达率预填充 `TTFT P99` 从 `313.52 ms` 压低至 **131.56 ms**（**-58.0%**），将规划窗口内 GPU 空等 CUDA 提交的耗时从 `94.96 ms` 降至 **4.14 ms**（**-95.6%**），并在 `Qwen3.6-35B-A3B` 上带来 **+5.37%** 稳定吞吐增益（【作者报告】）。vLLM [#65128](https://github.com/vllm-project/vllm/pull/65128) 为 ROCm `8×MI355X` 打通了 `MoRI EPv2`（原生与基于 SDMA 的 AsyncLL）与 `--enable-dbo`（双批重叠），使 DeepSeek-V4-Pro Prefill 吞吐分别提速 **+14.0%** / **+21.9%**（Decode 拆分反向慢 25%~27%，作者建议通过阈值关闭解码 DBO，【作者报告】）。SGLang [#53050](https://github.com/sgl-project/sglang/pull/53050) 则正式为 Kimi-K3.1 合入在线 EPLB 专家动态迁移，在 `8×GB300`（TP8/DCP8/EP8，`megamoe`）200 题 GSM8K 实测触发 8 次在线再平衡且 **0 错误、得分 98.00%**（【作者报告】）。

---

## 五、NCCL M2N（M-to-N 多对多跨组 / 异构 / RL 权重同步）

### 1. 本类重点条目与交叉关联

| 项目 | 编号与链接 | 创建 / 更新时间 (UTC+8) | 当前状态 | 核心聚焦与技术归属 | 数据可信度 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| vLLM | [#69590](https://github.com/vllm-project/vllm/issues/69590) | 2026-11-24 15:54<br>2026-11-27 09:33 | `open (RFC)` | `[RFC] Fault Tolerance for RL Workloads in vLLM`（系统对比 `nccl_m2n` 等后端） | 设计论证 +<br>代码现状核对 |
| SGLang | [#51234](https://github.com/sgl-project/sglang/pull/51234) | 2026-11-18 19:51<br>2026-11-26 09:55 | `merged` | 跨异构 Attention TP（如 TP2→TP1）NVFP4 page-row KV 传输<br>（注：主归第六类 RDMA，此处标注 M→N 拓扑映射部分） | 【作者报告】 |

### 2. 深度解析：vLLM [#69590](https://github.com/vllm-project/vllm/issues/69590) — RL 权重同步通道的容错架构选型

- **传输机制（控制/传输层对比）**：针对 RL 训练端向多组 Rollout 推理引擎持续热更新权重时的弹性容错难题，该 RFC 提出了 **4 步容错恢复周期**，并对现存三大传输底座进行了精确的“故障爆炸半径”定性对比：
  1. **`nccl` / `nccl_m2n`**：存在整个通信组级别的强同步爆炸半径（group-wide blast radius），任一节点掉线均会破坏集合通信状态且**无法支持单节点脱离后的独立补追（independent catch-up）**，须全组重建或配合特定快照隔离。
  2. **`sharded_rdt`**：虽可按分片推送，但在消费者静态配置下仍存在最长 `300s` 的同步等待阻塞窗口。
  3. **`modelexpress` / `connex`（含 `sparse_disk`）**：依托单边 RDMA pull 或持久化媒介实现**零通信组爆炸半径**的按需拉取与独立追赶，单推理节点崩溃重启后可直接向权威源重拉缺失版本而不拖拽训练器或健康副本。
- **数据面优化**：文中对比了不同后端的端侧暂存与聚合开销——常规全量 `nccl` 广播需要约 `2 GiB` 持久化接收缓存，而 `nccl_m2n` 将多对多转换开销降至约 `256 MiB` 临时暂存并避免在 Trainer 侧触发全量 gather。
- **工程落地路线**：RFC 已拆分并挂出 **3 个前置基础 PR 实施计划**（控制面消息队列 drain 与 `call_id` 幂等对齐、显式 `comm shutdown` 防止通信器句柄泄露、以及引擎暴露 `has_incomplete_weight_update` 状态防读脏权重），目前处于积极社区讨论期（最近更新于 `2026-11-27 09:33 +08:00`）。

---

## 六、RDMA / WeightBridge / Connex（TransferEngine、Mooncake、NIXL、Mori、Connex）

### 1. 本类重点条目总览

| 项目 | 编号与链接 | 创建 / 更新时间 (UTC+8) | 当前状态 | 核心聚焦与技术归属 | 数据可信度 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| vLLM | [#63805](https://github.com/vllm-project/vllm/pull/63805) | 2026-10-27 02:06<br>2026-11-24 16:19 | `merged` | `Connex` 单边 RDMA pull + 树形扇出 RL 权重同步后端 | 【作者报告】<br>（含单机/跨机 caveat） |
| vLLM | [#67539](https://github.com/vllm-project/vllm/pull/67539)<br>[#68684](https://github.com/vllm-project/vllm/pull/68684) | 2026-11-14 03:14<br>2026-11-23 10:34 | `merged` | Engram 共享池：GPU 端直写 `mlx5` WQE + NVLink 混合分片及 Qwen4-Exp 共享 | 【作者报告】 |
| vLLM | [#65613](https://github.com/vllm-project/vllm/pull/65613) | 2026-11-04 15:38<br>2026-11-26 23:07 | `open` | `MooncakeConnector` 新增可选 `layerwise` 逐层边算边传模式 | 【作者/联测报告】<br>（未见完全第三方复现） |
| vLLM | [#60843](https://github.com/vllm-project/vllm/pull/60843) | 2026-10-09 20:30<br>2026-11-27 04:21 | `open` | 集成 GPU（GB10/Thor）`--kv-cache-host-pinned` 实现零拷贝 NIXL RDMA | 【作者报告】+<br>**【独立验证】** |
| SGLang | [#46460](https://github.com/sgl-project/sglang/pull/46460)<br>[#47462](https://github.com/sgl-project/sglang/pull/47462) | 2026-10-26 02:58<br>2026-11-26 14:05 | `merged` | PD 传输抽象重构：抽离 `MooncakeTransport` 与 `MoriTransport` | 【作者报告】 |
| SGLang | [#46614](https://github.com/sgl-project/sglang/pull/46614)<br>[#53217](https://github.com/sgl-project/sglang/pull/53217) | 2026-10-26 23:51<br>2026-11-27 03:23 | `open` | 抽离 `NixlTransport`（#46614）并补齐通用 `Transport` 控制面 `Peer` 抽象（#53217） | **【第三方审校实测】**<br>（#46614） |
| SGLang | [#52906](https://github.com/sgl-project/sglang/pull/52906)<br>[#49468](https://github.com/sgl-project/sglang/pull/49468) | 2026-11-10 13:06<br>2026-11-25 21:17 | `merged` | Mooncake Direct Linker 单次 range 限 4096（#52906）与 fence 前预构建元数据（#49468） | 【作者报告】 |
| SGLang | [#53365](https://github.com/sgl-project/sglang/pull/53365)<br>[#48874](https://github.com/sgl-project/sglang/pull/48874) | 2026-11-06 17:23<br>2026-11-27 10:20 | `merged` (#53365)<br>`open` (#48874) | NPU DSA layer split 切回 `mooncake`（#53365）；全局层 ID 配对防止错槽（#48874） | **【社区交叉实测】** |
| SGLang | [#51234](https://github.com/sgl-project/sglang/pull/51234) | 2026-11-18 19:51<br>2026-11-26 09:55 | `merged` | 异构 Attention TP（TP2→TP1）NVFP4 page-row KV 传输与 DFlash 尾裁剪 | 【作者报告】 |
| SGLang | [#46248](https://github.com/sgl-project/sglang/pull/46248) | 2026-10-24 12:39<br>2026-11-26 19:54 | `merged` | HiCache 统一 Engram 存储后端 + Mooncake 后端落地 Qwen4-Exp | 【作者报告】 |
| SGLang | [#51722](https://github.com/sgl-project/sglang/pull/51722) | 2026-11-20 12:50<br>2026-11-26 22:45 | `draft` | 分片 KV `PageInterleavePoolAllocator` 主机侧免 sync 释放（4 部曲之 1/4） | 【作者报告】 |
| SGLang | [#48842](https://github.com/sgl-project/sglang/pull/48842) | 2026-11-06 15:42<br>2026-11-27 05:04 | `open` | DFlash 滑动窗 draft 私有环形 KV 池适配 NIXL PD，压缩 90.2% draft 显存 | 【作者报告】 |
| SGLang | [#48590](https://github.com/sgl-project/sglang/pull/48590) | 2026-11-05 15:48<br>2026-11-24 11:54 | `open` | Mooncake P/D 集成可选 `KVServe` KV 压缩编码（面向跨地域/弱网链路） | 待 CI 基准验证 |

### 2. 重点条目双层技术拆解与验证细节

- **vLLM [#63805](https://github.com/vllm-project/vllm/pull/63805) — `Connex` 单边 RDMA Pull 权重同步引擎合入**
  - **传输机制**：新增面向 RL 场景的 `Connex` 权重传输后端，完全抛弃集群双边集合通信耦合，改用**单边 RDMA Read/Pull + 树形多级扇出**控制逻辑：已同步完权重的 Worker 即刻升格为新的上游供源节点，支持新实例运行中动态加入及任意数据源断连后的自动切源恢复。
  - **数据面优化**：直接对等读取已注册张量页，无需经 Trainer 侧额外拼包。
  - **测试与性能（【作者报告】，CI 仅含 mock 逻辑测试）**：在 `A40 + 100Gb IB` 跨机实测中（对比 NCCL over IPoIB sockets，作者明确注明此拓扑基线限制）：`0.99 GB / 3 接收端`耗时 `0.39 s vs 0.61 s`，`3.1 GB / 3 接收端` `1.19 s vs 1.95 s`，`16.1 GB / 2 接收端` `3.33 s vs 5.82 s`；中途强杀 1 个数据源节点后，系统仅耗时 **0.35 s** 即完成重路由切换。但作者坦承在单节点内 `Llama-3-8B` 传输反而慢于 NCCL（`2.149 s vs 0.798 s`），因单边 RDMA 流量需绕行网卡 PCIe 回路而非走 NVLink 直通。

- **vLLM [#67539](https://github.com/vllm-project/vllm/pull/67539) & [#68684](https://github.com/vllm-project/vllm/pull/68684) — Engram 跨引擎池 GPU 直写 RDMA WQE 落地**（交叉关联第一类 [#68685](https://github.com/vllm-project/vllm/pull/68685)）
  - **传输机制**：打破传统 RDMA 需经过 CPU 通知控制线程下发建链的延迟瓶颈，在 GPU 核函数内部直接组装 `mlx5` RDMA 工作队列元素（WQE）并**从 GPU 端直接敲响 NIC Doorbell**，配合 `peer_group_rdma_inflight=8` 进行深度限流，并根据目标节点拓扑自动路由至节点内 NVLink Fabric 或跨机节点间 RDMA。
  - **数据面优化**：将 `DeepSeek-V4.1` 及 `Qwen3.8-Flash-Next-FP8`（`23.84 GiB` PLE 嵌入表）按分片打散至多引擎池进行细粒度随机查表搬运。
  - **测试与性能（【作者报告】）**：在 `GB200（2×4 GPU）` 测试 `8K token` 查找延时，NVLink 对等路由耗时仅 **0.257 ms**，显著低于主机中转 RDMA（`5.3~6.9 ms`）与未拆分前纯 HBM 本地常驻查表拥堵基线（`3.58 ms`）；`c=64` 端到端服务吞吐达 `8,730 tok/s`（对比基线 `8,497~8,703 tok/s` 保持无损）。

- **vLLM [#65613](https://github.com/vllm-project/vllm/pull/65613) — `MooncakeConnector` 逐层流水化重叠传输 (`layerwise`)**
  - **传输机制**：保持与 `request` 模式统一的注册、握手元数据与租约心跳协议，新增 `"transfer_mode": "layerwise"`，通过 `save_kv_layer()` 钩子与按 `layerwise_transfer_interval` 批控提交异步 `WRITE`，并在 `GPUModelRunnerV2` 步初引入 `prepare_kv_writes()` 栅栏排空被取消的传输，确保不会污染即将复用的物理块。
  - **数据面优化**：将“整请求计算完再全量发 KV”的串行关键路径拆解为“Prefill 算出一层、异步写出该层”（支持 MHA、MLA/indexer、SWA、Mamba 状态与异构 PP/PCP），极大掩盖大 KV 落网延迟。
  - **测试与性能（【作者/评论复现】，`@nwpu-zxr` 于 11-24 提交全套 15 组实测且为 PR 正文所引用，尚待外部独立第三方校验）**：在 `8×H20（P: TP4 / D: TP4）` 跑 `GLM-5.3-Flash`（15 组前缀/后缀组合共计 1,792 请求），均值/P90/P99 TTFT 全线下跌——`4K 前缀 + 512 后缀 (c=32)` 改善最显著，均值 TTFT 由 `2,924.2 ms` 降至 **1,675.6 ms**（**-42.7%**）、`P90` 由 `5,189.0 ms` 降至 **2,538.9 ms**（**-51.1%**）、`P99` 由 `5,212.3 ms` 降至 **2,566.1 ms**（**-50.8%**）；`128K + 4K` 场景 `P99` 亦节省 **1,251.7 ms**（`-20.8%`）。

- **vLLM [#60843](https://github.com/vllm-project/vllm/pull/60843) — 集成 GPU 宿主机钉扎 KV 与零拷贝安全竞态解决**
  - **传输机制**：针对 `GB10 / Thor` 等统一内存架构集成 GPU（`INTEGRATED=1, GDR=0, DMA_BUF=0`）无法对常规设备缓冲 `ibv_reg_mr` 的痛点，提供 `--kv-cache-host-pinned` 以 `cudaHostAllocWriteCombined | cudaHostAllocMapped` 分配 KV 池（作者踩坑实证：`cuMemCreate(HOST_NUMA)` 仍会被 NIXL 内嵌 UCX 1.23 的 `uct_cuda_copy_detect_vmm()` 硬编码误判为 `CUDA` 内存从而被迫走 `2.6 GB/s` 的软模拟 staging！唯有 `cudaHostAlloc` 能触发双端 200G RoCE 端口 50/50 分流 `rc_mlx5` 零拷贝直写）。
  - **数据面优化与零拷贝竞态修复**：GPU 直接读取写合并物理页在注意力阶段零开销（`39.4 vs 39.3 µs`），虽让 Mamba/GDN 重读有 `+1.5%` ITL 代价，却彻底消除了 ~550ms/请求的跨卡拷贝。**核心工程洞察**：高速 RDMA 将 256MB 传输从 `600 ms` 压至 `16.8 ms` 后，Decode 端旧请求释放 KV 块时，其尾随的 **MTP drafter 核函数尚未执行完**，新请求即在同一秒抢用同批物理块并遭 NIC 覆写，导致混合模型必现 `illegal memory access` 崩溃！作者据此在 `3caa1251bb` 新增 `delay_free_blocks` 机制，利用两次 `start_load_kv()` 之后记录的 CUDA `Event.query()`（非阻塞轮询）延后释放约两步，实测 `30/30` 并发混合模型零崩溃。
  - **测试与验证（【作者报告】+【独立验证】）**：作者在 `2×DGX Spark（Qwen3.8-27B-NVFP4，MTP k=3）` 实测 `batch=1/8/32` KV 传输延迟分别从 `553 → 16.8 ms`（**33× 提速**）、`1207 → 129 ms`、`14811 → 234 ms`，TTFT 分别下降 **39% / 43% / 83%**。社区成员 `@gitbisector` 在**另一套独立的 `2×DGX Spark`（UCX 1.22 + NIXL 1.4.1）成功独立复现了传输提速与注册表差异**（329 MB 传输由 `177 → 115 ms`，同时独立指出了当时旧版本 VMM UCX 回退问题、`sleep/wake` 丢失内存属性及单测段圆整 bug），作者已逐一修补闭环。

- **SGLang PD `Transport` 重构四部曲：[#46460](https://github.com/sgl-project/sglang/pull/46460)、[#47462](https://github.com/sgl-project/sglang/pull/47462)、[#46614](https://github.com/sgl-project/sglang/pull/46614) 与 [#53217](https://github.com/sgl-project/sglang/pull/53217)**
  - **传输机制与控制/数据分层**：继上周合入 `MooncakeTransport`（[#46460](https://github.com/sgl-project/sglang/pull/46460)）后，本周主干正式合入 `MoriTransport`（[#47462](https://github.com/sgl-project/sglang/pull/47462)），将底层通道的注册、写入和状态轮询全面退居统一接口背后。正在评审的 [#46614](https://github.com/sgl-project/sglang/pull/46614)（`NixlTransport`）将 NIXL agent 与 strided/packed 描述符生命周期全权收纳；最新拆出的 [#53217](https://github.com/sgl-project/sglang/pull/53217) 则着手统一控制面，给 `Transport` 增加 `export_buffers` / `import_buffers` / `release_remote` 以及原子切换的 `Peer` 句柄，解决旧版重新注册逐表覆盖导致正在服务的传输崩溃隐患。
  - **测试与验证**：[#46614](https://github.com/sgl-project/sglang/pull/46614) 获得了 `@livingshade` 在 `1×H200` 上的独立对比测试（【第三方审校实测】）：涵盖 `Qwen3-8B`、`Qwen3.5-4B` 以及异构 TP (`P TP1 / D TP2` `gpt-oss-20b`) 开启 KV packing 场景，验证吞吐无退步且 KV packing 开启时 `c=64` 吞吐从 `8,096` 升至 `8,467 tok/s`、平均 TTFT 从 `536 ms` 降至 `459 ms`。

- **SGLang Mooncake Linker / HiCache / NPU / Sharding 矩阵优化**
  - **Mooncake Direct Linker 双修复（已合入）**：[#52906](https://github.com/sgl-project/sglang/pull/52906) 针对单次远程读取携带超万级不连续 range 时引爆 Mooncake 性能陡降的问题，将单次 ranged get 封顶在 **4,096 个 range** 分批发送，使 `MiniMax-M3.1-Flash`（B300 `>20 GB` 大批）恢复带宽由 `15.1–16.5 GB/s` 跃升至 **42.8–43.2 GB/s**（全批提速 `+43%~+58%`，【作者报告】）；[#49468](https://github.com/sgl-project/sglang/pull/49468) 则将每层组的 range 元数据构建移至 forward fence 之前完成，消除加载线程与 IO 线程池之间的 GIL 争抢，在 `3×8 B300` 上使 `≥8 GB` 批次的首组落地 `P90` 延迟由 `99 ms` 缩半至 **44 ms**，整批落地由 `184 → 161 ms`（【作者报告】）。
  - **昇腾 NPU 全局层 ID 对齐（[#53365](https://github.com/sgl-project/sglang/pull/53365) 已合入 / [#48874](https://github.com/sgl-project/sglang/pull/48874) 在审）**：针对异步 PP（如 P 侧 PP2 仅注册部分层而 D 侧 PP1 注册全层）按平坦位置切片导致 KV 错写至错误解码槽与输出乱码的严重故障，[#48874](https://github.com/sgl-project/sglang/pull/48874) 改按全局 layer ID 精确配对缓冲区，并将 DSV4 C4 状态并入 SWA 整环按页传输；[#53365](https://github.com/sgl-project/sglang/pull/53365) 随即将 NPU DSA layer split 默认后端从老旧直接 `ascend` 切回统一 `mooncake`（MemFabric）。社区 `@Estrella-xx` 在 `16×昇腾 NPU`（`GLM-5.2-w4a8`，P=TP8+CP8+PP2, D=TP8）实测：乱码故障彻底消除，GSM8K 达 **97.2%**（1,319 题），65K 上下文 TTFT 从 `9,469.40 ms` 改善至 **9,201.52 ms**（【社区交叉实测】）。
  - **存储、分页与异构传输联动优化**：
    - [#46248](https://github.com/sgl-project/sglang/pull/46248)（`merged`）：HiCache 建立统一 Engram 存储后端与 Mooncake 适配，`L20Z TP4/EP4` 将 4 片 `11.92 GiB` PLE 表拆开存放以绕开 PyTorch 分配器 16 GiB 阶梯对齐浪费，Host PSS 内存由 `81.23 GiB` 降至 **64.96 GiB**（节省 **16.26 GiB**，`376` 项测试通过，【作者报告】）。
    - [#51234](https://github.com/sgl-project/sglang/pull/51234)（`merged`）：打通异构 Attention TP（`TP2 → TP1`）下的 `NVFP4 page-row` KV 直接传输与 DFlash 投机滑窗尾页裁剪。
    - [#51722](https://github.com/sgl-project/sglang/pull/51722)（`draft`）：`PageInterleavePoolAllocator` 利用已知的请求 `rotation_base` 在主机端用解析步长切片算出所属页类归属，彻底省去释放/驱逐时的设备 `.tolist()` D2H 同步，在 `4×B300 (TP2×PP2)` 6 步 trace 中砍掉 **400 / 916** 次 `cudaStreamSynchronize`，吞吐提升 **+3.35% ~ +5.90%**，P50 TTFT 下降 `2.87% ~ 5.88%`（【作者报告】）。
    - [#48842](https://github.com/sgl-project/sglang/pull/48842)（`open`）：`--speculative-draft-window-kv` 仅在 NIXL PD 上传输与缓存 DFlash 所需的局部滑动窗后缀（每请求独立环形池 + 事件完成异步复用槽位），在 `4×H200` `GLM-5.3-Flash` 将 draft 显存从 `8.60 GiB` 狂降至 **~0.84 GiB**（**-90.2%**），反哺目标模型 KV 容量从 `3.60M` 增至 **4.99M tokens**（**+38.5%**），GSM8K 保持 `95.8%~96.1%`（【作者报告】）。

---

## 七、sparse_disk（稀疏权重 / KV / Checkpoint 落盘、加载或存储优化）

### 1. 本类重点条目总览

| 项目 | 编号与链接 | 创建 / 更新时间 (UTC+8) | 当前状态 | 核心聚焦与技术归属 | 数据可信度 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| vLLM | [#69112](https://github.com/vllm-project/vllm/pull/69112) | 2026-11-21 18:44<br>2026-11-26 23:11 | `merged` | RL 新增 `sparse_disk` 稀疏增量权重落盘与动态重载后端 | 【作者报告】 |
| vLLM | [#61083](https://github.com/vllm-project/vllm/pull/61083) | 2026-10-11 22:23<br>2026-11-27 07:24 | `closed` | 同方向早期稀疏存储权重传递方案被关闭让位于 #69112 | 仅状态跟踪 |
| vLLM | [#66805](https://github.com/vllm-project/vllm/pull/66805) | 2026-11-10 20:17<br>2026-11-26 22:41 | `merged` | KV Offload 新增 GPUDirect Storage (`GDSOffloadingSpec`) 直读支持 | 【作者报告】 |
| vLLM | [#66969](https://github.com/vllm-project/vllm/pull/66969)<br>[#67301](https://github.com/vllm-project/vllm/pull/67301) | 2026-11-11 14:07<br>2026-11-25 09:58 | `merged` | HF3FS KV 连接器适配非 CUDA 设备（#66969）并修复 PP rank 存储派生错误（#67301） | 仅主干合入验证 |
| SGLang | [#42254](https://github.com/sgl-project/sglang/pull/42254) | 2026-10-03 03:14<br>2026-11-21 01:26 | `merged` | Foundry 适配器实现 CUDA Graph 磁盘快速持久化存/载 | 【作者报告】 |
| SGLang | [#51314](https://github.com/sgl-project/sglang/pull/51314) | 2026-11-19 03:39<br>2026-11-26 02:27 | `open` | EP 加载跳过非本地专家张量 + 节点共享分片 `pread` 预取重构 | 【作者报告】 |
| SGLang | [#53151](https://github.com/sgl-project/sglang/issues/53151) | 2026-11-26 02:32<br>2026-11-27 03:57 | `open (Issue)` | 提案：经 `.safetensors` 离线构建与 AOT 注入固定 `KV-Cartridges` 至 RadixCache | 方案设计阶段 |

### 2. 重点条目双层技术拆解与验证细节

- **vLLM [#69112](https://github.com/vllm-project/vllm/pull/69112) — RL 权重同步新增 `sparse_disk` 后端**（竞品 [#61083](https://github.com/vllm-project/vllm/pull/61083) 已关闭）
  - **传输机制**：彻底剥离 Trainer 与推理引擎之间对实时在网集合通信（如 NCCL）的强时间耦合，改用共享/高速文件系统（`sparse_disk`）作为中继载体：Trainer 将基础基座权重及每步稀疏增量变更写入带版本号及校验状态的持久化目录，Inference Worker 按步触发或按需从盘上冷/热挂载（支持仅元数据 reload-only 回放），天生免疫消费者掉线对训练组的反向阻塞。
  - **数据面优化**：仅持久化与加载实际发生变更的稀疏参数增量及索引张量（如仅 `0.1% / 1% / 3%` 比例参数变动），避免动辄数百 GB 全量 checkpoint 刷盘与逐页搬运。
  - **测试与性能（【作者报告】，CPU 6 项单测通过，GPU 测试运行于作者本地 H20，未见第三方独立验证）**：
    - `Qwen3-30B-A3B BF16 TP4 (H20)` 9 个版本实测（`14.24 GiB/worker` 钉扎内存）：首次全量更新 `14.0 s`，纯 `reload-only` **0.65–0.66 s**；稀疏度 `0.1% / 1% / 3%` 增量更新的推理停顿分别为 **0.90–1.73 s / 1.47–1.77 s / 2.98–3.48 s**（作者给出同机对照参考：同节点 `sparse NCCL` 约 `2.0–2.4 s`，`dense NCCL load_plan` 约 `0.74–0.90 s`）。
    - `Qwen3.5-397B-A17B-FP8 TP8`（`46.75 GiB/worker`）：首次更新 `112.6 s`，reload **3.31 s**，`0.1% / 1%` 增量更新耗时 **3.44–4.28 s / 3.70 s**，故障重启连续回放 9 个历史版本仅需 `23.6 s`。

- **vLLM [#66805](https://github.com/vllm-project/vllm/pull/66805)、[#66969](https://github.com/vllm-project/vllm/pull/66969) & [#67301](https://github.com/vllm-project/vllm/pull/67301) — GDS 与 HF3FS 存储卸载演进**
  - **传输机制与数据面优化**：[#66805](https://github.com/vllm-project/vllm/pull/66805) 基于现有文件系统 KV Offloading 框架引入 `GDSOffloadingSpec`（GPUDirect Storage），允许存储设备经 PCIe DMA 旁路 CPU 内存与系统调用直接读写 GPU 显存 KV 块，并配合 `BLHNC` 张量布局 + Tiering write / GDS read 实现高速回填；`8×H100 Meta-Llama-3.1-8B` 实测 **KV Loading 吞吐提升超 2×**（【作者报告】，含 `test_gds_worker.py` 等单测）。[#66969](https://github.com/vllm-project/vllm/pull/66969) 与 [#67301](https://github.com/vllm-project/vllm/pull/67301) 分别解除了 HF3FS KV 连接器对 CUDA 设备枚举的硬绑定并修正了流水线并行下各阶段派生 `storage_rank` 冲突的数据错位 bug。

- **SGLang [#51314](https://github.com/sgl-project/sglang/pull/51314)（EP 模型加载重构）、[#42254](https://github.com/sgl-project/sglang/pull/42254)（Foundry 图持久化）与 [#53151](https://github.com/sgl-project/sglang/issues/53151)（AOT `KV-Cartridges`）**
  - **传输/IO 机制与数据面优化**：
    - [#51314](https://github.com/sgl-project/sglang/pull/51314)（叠加于 [#51312](https://github.com/sgl-project/sglang/pull/51312)）：彻底重写 EP 模式下的 `safetensors` 读取管线——在创建张量内存映射视图前即根据 `_checkpoint_tensor_readers` 过滤并跳过非本地路由专家（DeepSeek-V4-Pro EP16 下每卡跳过 15/16 即 131,760 个专家张量，省去约 80s 纯视图构建 CPU 开销）；同时摒弃 `safe_open` 私有可写映射下低至 `2–7 GB/s` 的拷贝路径，改为节点内部各 rank 协同按序以 `pread`（将小于 `4 MiB` 的微小专家标量合并批读）将本节点共享需求预先读入常规主机内存池（带宽跃升至 `28–30 GB/s`），并在 GB300 上拷贝前主动触发缺页防止驱动态同步缺页停顿（`23` 项+`53` 项增强单测均通过）。
    - **测试与性能（【作者报告】）**：在 `4 节点×4 GB300 (DP16+EP16)` 冷加载实测中，`Kimi-K3.1-Pro` 在 Lustre 上由 `511.3 s` 缩至 **41.5 s**（**-92%**）、在 NFS 上由 `1,150.1 s` 缩至 **44.8 s**；`DeepSeek-V4-Pro` Lustre 由 `136.4 s` 降至 **19.7 s**（**-86%**）；同时与主干实现校验和逐字节一致。
    - [#42254](https://github.com/sgl-project/sglang/pull/42254)（`merged`）：接入 Foundry 适配器，将原本冷启动耗时 `40–120 s` 的 CUDA Graph 捕获结果序列化持久化至磁盘并支持秒级反序列化加载（【作者报告】）。
    - [#53151](https://github.com/sgl-project/sglang/issues/53151)（`open Issue`）：提议将大型静态 Agent 系统提示词/规则集离线编译为带模型及 RoPE/Tokenizer 指纹校验的 `.safetensors` `KV-Cartridges` 制品，启动或按需时经 pinned H2D 散射写入 `MHATokenToKVPool` 并调用 `inc_lock_ref` 锁入 `RadixCache` 受保护区以彻底剥离生产 GPU 预填充消耗。

---

## 本期无实质代码或方案更新的旧 PR / Issue 清单（单列核验）

经自动事件流比对与人工抽检，共有 **145** 条既有记录（vLLM **92** 条、SGLang **53** 条）在本时间窗口内仅发生：**① Stale 机器人自动关闭/打标**；**② 仅发 `/ci run` / `/rerun-failed-ci` 或普通 rebase 而无实质代码或设计变更**；**③ 仅由关联分支合并或标签修改导致 `updated_at` 刷新**。按分类分布如下：`CUDA/NPU IPC`（12）、`消息 IPC`（17）、`Dense NCCL`（18）、`Sparse NCCL`（27）、`NCCL M2N`（2）、`RDMA/WeightBridge/Connex`（68）、`sparse_disk`（1）。以下列举核心代表清单备查：

| 项目与编号 | 当前状态 | 创建 / 最后更新 (UTC+8) | 原标题（含关键范围） | 本期内活动性质判定 |
| :--- | :---: | :--- | :--- | :--- |
| vLLM [#68578](https://github.com/vllm-project/vllm/pull/68578) | `open` | 2026-11-19 12:26<br>2026-11-21 07:13 | `[RL][Weight Transfer] IPC: sync the trainer before an unpacked send on one rank` | 仅例行 CI 重试命令，无实质代码/方案变更 |
| vLLM [#68759](https://github.com/vllm-project/vllm/pull/68759) | `open` | 2026-11-20 00:24<br>2026-11-25 20:21 | `[ROCm] Share the AITER IPC all-gather helper; use it for the DCP group` | 仅机器人与标签维护变更 |
| vLLM [#68065](https://github.com/vllm-project/vllm/pull/68065) | `draft` | 2026-11-17 11:19<br>2026-11-21 05:29 | `[RL][Weight Transfer] Packed NCCL: planned producer and planned receive into the model` | 仅标签变更，无代码提交或新讨论 |
| vLLM [#64418](https://github.com/vllm-project/vllm/issues/64418) | `open` | 2026-10-29 11:54<br>2026-11-21 12:49 | `[RFC]: Load plan — an engine-neutral API for sharded weight transfer` | 窗口内无实质评论与设计修订 |
| vLLM [#68224](https://github.com/vllm-project/vllm/pull/68224) | `open` | 2026-11-18 03:40<br>2026-11-26 05:33 | `[MoE] Consume expanded DeepEP FP8/FP4 rows directly in DeepGEMM` | 仅例行 CI 命令，无新补丁 |
| vLLM [#57968](https://github.com/vllm-project/vllm/pull/57968) | `open` | 2026-09-21 22:58<br>2026-11-27 09:56 | `[RL] Deliver routed experts through shared objects under namespaces` | 仅 stale 巡检触碰，无实质变更 |
| vLLM [#48720](https://github.com/vllm-project/vllm/issues/48720) | `closed` | 2026-07-15 17:12<br>2026-11-27 09:38 | `[RFC] TP-wide step-consensus guard with NCCL RAS integration` | stale 机器人自动关闭 |
| vLLM [#48504](https://github.com/vllm-project/vllm/issues/48504) | `closed` | 2026-07-14 00:19<br>2026-11-27 09:39 | `[RFC]: GDS support for filesystem KV-cache offloading`（功能已由 #66805 实现） | stale 机器人自动关闭 |
| vLLM [#54002](https://github.com/vllm-project/vllm/issues/54002) | `open` | 2026-08-27 13:43<br>2026-11-26 09:32 | `[Bug]: crashed engine leaks /dev/shm/vllm_offload_*.mmap` | 窗口内无实质讨论或 PR 关联修复 |
| SGLang [#46208](https://github.com/sgl-project/sglang/pull/46208) | `open` | 2026-10-24 10:03<br>2026-11-27 09:27 | `[Feat] [NPU] multimodal: support mm_feature_transport=npu_ipc` | 仅例行 CI 命令重跑 |
| SGLang [#48653](https://github.com/sgl-project/sglang/pull/48653) | `open` | 2026-11-05 20:13<br>2026-11-26 17:19 | `[Feat] [MLU] platforms: Add tensor IPC support for weight updates` | 仅例行 CI 触发与标签更新 |

> **另附 7 条时间窗口边界剔除说明（已核验 `merged_at` 均早于 `2026-11-20 10:30 +08:00`，不计入本周合入统计）**：  
> - vLLM：[#68227](https://github.com/vllm-project/vllm/pull/68227)（merged `11-20 09:28` NIXL 失联处理）、[#51207](https://github.com/vllm-project/vllm/pull/51207)（merged `10-10 07:13`，仅因 [#69672](https://github.com/vllm-project/vllm/pull/69672) 作者于 `11-24` 留言致谢上浮）、[#61442](https://github.com/vllm-project/vllm/pull/61442) & [#61468](https://github.com/vllm-project/vllm/pull/61468)（10 月合并，仅 `11-26` 标签同步）。  
> - SGLang：[#51455](https://github.com/sgl-project/sglang/pull/51455)（merged `11-20 07:54` PD DCP 打包）、[#31144](https://github.com/sgl-project/sglang/pull/31144)（7 月合并，本周因相关议题提及更新）、[#39565](https://github.com/sgl-project/sglang/pull/39565)（9 月合并，因标签维护更新）。

---

## 综合分析：两社区技术路线对比、工程风险与下周重点跟踪

### 1. vLLM vs SGLang 技术演进路线对比

| 技术维度 | vLLM 本周路线特征 | SGLang 本周路线特征 |
| :--- | :--- | :--- |
| **RL 权重同步与容错体系** | 围绕“去组网强耦合、消除爆炸半径”快速定型：合入 **Connex** 单边 RDMA pull（[#63805](https://github.com/vllm-project/vllm/pull/63805)）与 **sparse_disk** 增量落盘（[#69112](https://github.com/vllm-project/vllm/pull/69112)），并由 RFC [#69590](https://github.com/vllm-project/vllm/issues/69590) 明确指出 `nccl_m2n` 组级故障弱点，将架构全面导向按需 pull + 独立追赶。 | 更偏重服务自身弹性与线上权重重构：依托 Mooncake 组管理完成 **`elastic-ep` 运行时无冷启缩容**（[#33111](https://github.com/sgl-project/sglang/pull/33111)，停顿 0.74s）与 **Kimi-K3 在线 EPLB 重排**（[#53050](https://github.com/sgl-project/sglang/pull/53050)）。 |
| **NVLink 域内存池（EGM / VMM）** | 双轨并行推进：一方面通过 `preload daemon`（[#68210](https://github.com/vllm-project/vllm/pull/68210) `vmm_ipc`、[#69627](https://github.com/vllm-project/vllm/pull/69627) Engram CPU offload）加速实例重启；另一方面以底层核融合（[#67539](https://github.com/vllm-project/vllm/pull/67539) GPU 直写 `mlx5` WQE + [#68685](https://github.com/vllm-project/vllm/pull/68685) Grace EGM）服务超大规模 Engram 池。 | 围绕 HiCache L3 生态演进：合入 **Mooncake EGM Store**（[#51416](https://github.com/sgl-project/sglang/pull/51416) / [#52947](https://github.com/sgl-project/sglang/pull/52947)）与统一 Engram 存储（[#46248](https://github.com/sgl-project/sglang/pull/46248)），同时孵化零第三方依赖的纯原语 **`egm` L3 存储后端**（[#52881](https://github.com/sgl-project/sglang/pull/52881)）。 |
| **PD 分离与 RDMA 架构** | 在核心 `MooncakeConnector` 上做深度异步流水化（[#65613](https://github.com/vllm-project/vllm/pull/65613) `layerwise` 逐层边算边写）以及端云硬件专项适配（[#60843](https://github.com/vllm-project/vllm/pull/60843) GB10 集成 GPU 宿主机钉扎 KV 绕开 UCX VMM 判定陷阱）。 | 加速收敛全栈传输接口：**先数据面**（`MooncakeTransport` [#46460](https://github.com/sgl-project/sglang/pull/46460) + `MoriTransport` [#47462](https://github.com/sgl-project/sglang/pull/47462) 已合入，`NixlTransport` [#46614](https://github.com/sgl-project/sglang/pull/46614) 在审），**再控制面**（`Peer` 原子管理 [#53217](https://github.com/sgl-project/sglang/pull/53217)），辅以 Linker 批处理调优（[#52906](https://github.com/sgl-project/sglang/pull/52906) / [#49468](https://github.com/sgl-project/sglang/pull/49468)）。 |
| **集合通信与冷启动工程化** | 注重控制面全链路开销消减：推进 `zygote` 预热启动（[#69493](https://github.com/vllm-project/vllm/pull/69493)）、`prompt_embeds` 进 `torch_shm`（[#69672](https://github.com/vllm-project/vllm/pull/69672)）、`ShmTensorArena` 精确锁页（[#63822](https://github.com/vllm-project/vllm/pull/63822)）以及 `vllm-rs` Rust ZMQ 健壮性（[#67945](https://github.com/vllm-project/vllm/pull/67945) / [#70120](https://github.com/vllm-project/vllm/pull/70120)）。 | 聚焦底层性能反直觉陷阱排查与细粒度调优：关闭 SM90 默认 FlashInfer Fusion（[#51146](https://github.com/sgl-project/sglang/pull/51146)）、收敛 PyNccl 与 `torch.distributed` 双重通信器显存浪费（[#52963](https://github.com/sgl-project/sglang/pull/52963)）、调优 SM100 DeepEP SM 数（[#52236](https://github.com/sgl-project/sglang/pull/52236)）并强化 EP 权重冷加载（[#51314](https://github.com/sgl-project/sglang/pull/51314)）。 |

### 2. 核心技术与工程风险提示

1. **高速零拷贝 RDMA 与尾部异步计算核的生命周期竞态**：vLLM [#60843](https://github.com/vllm-project/vllm/pull/60843) 清晰揭示，一旦 RDMA 传输时间从数百毫秒压缩至 `~16 ms`，消费者前序请求的尾部核函数（如 MTP drafter）尚未完成，下个请求的网卡写就会直接踩踏刚释放回收的物理显存。所有绕过 CPU staging 的零拷贝路径（含集成 GPU、GPU Direct RDMA 及 SGLang VMM 推流设计）必须标配基于硬件 Event 查询的延迟释放保护。
2. **多 Rank 局部 Fallback 不一致及冷启动同步死锁**：SGLang [#50910](https://github.com/sgl-project/sglang/pull/50910) 暴露了仅靠单卡 `try-except` 本地回退 NCCL 导致组内通信语义分叉挂死的高危隐患，必须通过 CPU `gloo` MIN 共识表决保障“全退或全进”；同时 vLLM [#68138](https://github.com/vllm-project/vllm/pull/68138) 评论区暴露的 `SM120 TP8 Sparse MLA` 冷调优缓存引发 NCCL Watchdog 死锁风险需立即排查。
3. **跨容器部署环境下 `/dev/shm` 与网络命名空间判定盲区**：SGLang [#53309](https://github.com/sgl-project/sglang/issues/53309) / [#53445](https://github.com/sgl-project/sglang/pull/53445) 表明，K8s 集群中同宿主机不同 Pod 共享 `/dev/shm` 但隔离网络栈时，依赖共享内存可见性推断 `127.0.0.1` 回环直连会导致分布式启动静默卡死，vLLM 同类 `shm_broadcast` / `torch_shm` 部署场景亦需警惕类似假设。
4. **融合与新硬件传输路径的“负优化”风险**：本周接连出现三处实测反例——SM90 上 FlashInfer AllReduce Fusion 反向降速 `4.4%~8.2%`（SGLang [#51146](https://github.com/sgl-project/sglang/pull/51146)）、单机内 `Connex` 绕网卡慢于 NCCL 2.7×（vLLM [#63805](https://github.com/vllm-project/vllm/pull/63805)）、`MoRI EPv2 DBO` 在解码拆分场景降速 `25%~27%`（vLLM [#65128](https://github.com/vllm-project/vllm/pull/65128)），证明硬件微架构差异下必须以实测 AB 为准绳，切忌盲目默认开启。
5. **第三方独立验证覆盖面仍待加强**：本期除 vLLM [#60843](https://github.com/vllm-project/vllm/pull/60843)、SGLang [#52197](https://github.com/sgl-project/sglang/pull/52197)、[#46614](https://github.com/sgl-project/sglang/pull/46614)、[#48874](https://github.com/sgl-project/sglang/pull/48874) 具备明确的跨作者/社区实机验证外，其余绝大多数跨节点 RDMA、DeepEP 及 B300/GB200/GB300 基准仍以**【作者报告】**或受限于 CI 硬件条件的 mock 单测为主，上生产前须在本方拓扑补齐长稳压测。

### 3. 下周重点跟踪清单

1. **vLLM [#69590](https://github.com/vllm-project/vllm/issues/69590) 前置 3 个 RL 容错 PR**：跟踪 MQ 排空与 `call_id` 幂等、通信器安全销毁及未完成权重更新查询接口的 PR 提交与合入进度。
2. **vLLM [#68366](https://github.com/vllm-project/vllm/pull/68366)（B300 DEP 特化融合）与 [#65613](https://github.com/vllm-project/vllm/pull/65613)（Mooncake `layerwise`）**：两者均已呈现大比例端到端增益与详尽日志，关注核心 Maintainer 的终审合入时机。
3. **vLLM [#60843](https://github.com/vllm-project/vllm/pull/60843) 与 [#68138](https://github.com/vllm-project/vllm/pull/68138)**：关注 Thor 实机验证、UCX 上游 VMM memtype 修复进程，以及 `#68138` 评论区所报 `SM120 TP8` 冷缓存 autotune 死锁是否定位为独立根因。
4. **vLLM [#68606](https://github.com/vllm-project/vllm/pull/68606)、[#69493](https://github.com/vllm-project/vllm/pull/69493) 与 [#63822](https://github.com/vllm-project/vllm/pull/63822)**：观察异步 EPLB 子进程、`zygote` 启动模式与 `ShmTensorArena` 按需锁页三大低开销基建能否顺利跨过 CI 并进入默认考量。
5. **SGLang PD `Transport` 收官（[#46614](https://github.com/sgl-project/sglang/pull/46614) & [#53217](https://github.com/sgl-project/sglang/pull/53217)）**：跟踪 `NixlTransport` 与统一控制面 `Peer` 抽象何时完成合入并清理 `conn.py` 冗余分支。
6. **SGLang [#52236](https://github.com/sgl-project/sglang/pull/52236)（B200 DeepEP 64 SM）、[#52963](https://github.com/sgl-project/sglang/pull/52963)（PyNccl 单通信器）与 [#51146](https://github.com/sgl-project/sglang/pull/51146)**：核实性能校准参数能否最快合入主干减少开箱即用的显存/延迟损耗。
7. **SGLang [#53445](https://github.com/sgl-project/sglang/pull/53445)（Pod `/dev/shm` NetNS 修复）与 [#48874](https://github.com/sgl-project/sglang/pull/48874)（NPU 全局层 ID 对齐）**：跟踪高发阻塞性生产 Bug 的主干合入。
8. **SGLang [#51314](https://github.com/sgl-project/sglang/pull/51314)（EP 模型极速预取）与 [#51722](https://github.com/sgl-project/sglang/pull/51722)（分片 KV 零 host-sync 4 部曲）**：关注前向负载与 IO 准备彻底重叠后的实际 PP 多机扩展表现。
9. **SGLang [#52881](https://github.com/sgl-project/sglang/pull/52881)（HiCache 原生 `egm` 后端）与 [#53151](https://github.com/sgl-project/sglang/issues/53151)（`KV-Cartridges`）**：跟踪 NVLink Fabric 原生扩展与离线 AOT 前缀固化机制的技术路线收敛情况（如是否并入统一 HiCache L3 存储接口）。
10. **AMD 生态跨层融合跟踪（SGLang [#50910](https://github.com/sgl-project/sglang/pull/50910) / [#51274](https://github.com/sgl-project/sglang/pull/51274) 与 vLLM [#65128](https://github.com/vllm-project/vllm/pull/65128)）**：关注 MI355X / gfx1250 平台上 Device IPC 与 MoRI AsyncLL 的工程合入进展。
