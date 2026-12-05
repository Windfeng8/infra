# vLLM 与 SGLang 社区周报：IPC、NCCL 与 Sparse NCCL 技术进展（2026-11-27 ~ 2026-12-04）

> **统计时间窗口**：`2026-11-27 10:30:00 (UTC+8)` 至 `2026-12-04 10:30:41 (UTC+8)`（对应 UTC：`2026-11-27T02:30:00Z` ~ `2026-12-04T02:30:41Z`）  
> **覆盖仓库**：`vllm-project/vllm`、`sgl-project/sglang`  
> **核验说明**：本报告基于 GitHub Search API 全量检索、主干 `main` 分支 Git 提交日志比对、重点 PR/Issue 详情与评论区时间线提取交叉核验而成；所有时间已统一换算为北京时间（`UTC+8`）。文中性能与测试结果均严格区分 **【作者报告】**（源自 PR/Issue 描述及作者自测日志，尚待第三方独立复现）与 **【独立验证】**（来自其他社区开发者复现或非作者环境实测确认）。

---

## 一、 本期核心总览与检索统计

### 1.1 执行摘要

1. **RL 权重同步进入“共享加载计划（Load Plan）”收拢期，M2N 专家缓冲缩减 16 倍**：vLLM 先后合入 [vllm#68038](https://github.com/vllm-project/vllm/pull/68038)（Sharded RDT 迁移至 Load Plan）与 [vllm#71384](https://github.com/vllm-project/vllm/pull/71384)（NCCL M2N 接入共享 Load Plan），统一由模型加载器派生张量直写目标并删去重复的私有路径；实测 32×GB200 Qwen3-235B-A22B 下 M2N 专家接收缓冲从 454.19 GB/sync 缩减 **16×**【作者报告】。
2. **无 P2P PCIe 消费卡/多卡服务器 AllReduce 迎来跨社区并发突围**：同位作者 `@LDD19` 在两社区同步提出 `PinnedHostAllReduce` 方案（[vllm#69979](https://github.com/vllm-project/vllm/pull/69979)、[vllm#69933](https://github.com/vllm-project/vllm/issues/69933)、[sglang#54159](https://github.com/sgl-project/sglang/pull/54159)），2×RTX 3080 小包延迟较 PyNccl 降低 **1.26–2.99×**【作者报告】，其中 [vllm#69979](https://github.com/vllm-project/vllm/pull/69979) 已获第三方开发者 `@mercant1982` 完成对齐性复现【独立验证】；同时针对 8×L4 无 P2P 服务器的 Host-Staged 大包方案（[vllm#70872](https://github.com/vllm-project/vllm/pull/70872)）与双 PCIe Switch 四卡拓扑专用核（[sglang#53590](https://github.com/sgl-project/sglang/pull/53590)）密集涌现。
3. **SGLang PD 分离传输控制面与异步就绪流全线合入**：SGLang 在一周内集中落地 `NixlTransport` 接口抽象（[sglang#46614](https://github.com/sgl-project/sglang/pull/46614)）、`/route` 后端与控制面版本协商（[sglang#53825](https://github.com/sgl-project/sglang/pull/53825)），并将 `prefill_complete` 延迟分配策略完整打通至 PP prefill、decode DCP 与 NIXL（[sglang#45337](https://github.com/sgl-project/sglang/pull/45337)、[sglang#53880](https://github.com/sgl-project/sglang/pull/53880)、[sglang#54576](https://github.com/sgl-project/sglang/pull/54576)、[sglang#54845](https://github.com/sgl-project/sglang/pull/54845)），配合将 DCP relayout 切分下沉至传输工作线程（[sglang#54812](https://github.com/sgl-project/sglang/pull/54812)、[sglang#54294](https://github.com/sgl-project/sglang/pull/54294)），实测中位 TTFT 降低 **14%**【作者报告】。
4. **稀疏通信与存储卸载双线并进**：Sparse NCCL 方面，vLLM 合入 Mooncake EP 后端（[vllm#58375](https://github.com/vllm-project/vllm/pull/58375)）、CuTeDSL Megakernel CPU 引导释放 526~638 MiB/GPU 显存（[vllm#70564](https://github.com/vllm-project/vllm/pull/70564)）、修复 EPLB 重复缓冲节省约 5.17 GiB 显存（[vllm#71076](https://github.com/vllm-project/vllm/pull/71076)）及常驻策略计算子进程（[vllm#68606](https://github.com/vllm-project/vllm/pull/68606)）；SGLang 合入 NPU LPLB 线性规划负载均衡（[sglang#50975](https://github.com/sgl-project/sglang/pull/50975)）与 HiCache KVCR/File L3 分层后端（[sglang#51381](https://github.com/sgl-project/sglang/pull/51381)、[sglang#52402](https://github.com/sgl-project/sglang/pull/52402)、[sglang#52462](https://github.com/sgl-project/sglang/pull/52462)）。
5. **多项高危生产故障暴露**：社区新报告了 B200 TP8 下 NVSwitch 异常触发 `trtllm` 回退生成全量乱码（[vllm#71690](https://github.com/vllm-project/vllm/issues/71690)）、`vllm-rs` 无界 ZMQ 发送阻塞挂死但 `/health` 仍返回 200 OK（[vllm#70054](https://github.com/vllm-project/vllm/issues/70054)）、`NCCL_COMM_BLOCKING=0` 下 PyNccl 分组收发直接报错（[vllm#71429](https://github.com/vllm-project/vllm/issues/71429)）、以及 SGLang HiCache File 跨 `--dtype` 静默复用导致乱码输出（[sglang#51045](https://github.com/sgl-project/sglang/issues/51045)）等严重稳定性缺陷。

### 1.2 检索池规模与七大分类分布

本期从 GitHub Search API 及两仓库主干 Git 提交中共汇集 **1,524** 条记录，剔除 7 条在时间窗口开始前已合并的条目后，窗口内有效候选池共 **1,517** 条（其中 vLLM 主干窗口提交 435 次/精筛核心 79 次；SGLang 主干窗口提交 684 次/精筛核心 152 次）。经标题、变更路径与技术主题强相关初筛及噪声去重，聚焦出 **887** 条强相关候选条目（含 100 条直接由主干 Git 提交补录、无原始 PR 创建时间戳的已合并条目），其按初筛归类及最终状态的精确分布如下表所示：

| 技术分类 | 强相关总计 | vLLM | SGLang | Merged（已合入） | Open（含 Draft） | Closed（未合关闭） | 窗口内新建 | 跨期活跃/Commit补录 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. CUDA/NPU IPC** | 44 | 25 | 19 | 9 | 23 | 12 | 22 | 22 |
| **2. 消息 IPC** | 26 | 14 | 12 | 12 | 12 | 2 | 8 | 18 |
| **3. Dense NCCL** | 109 | 57 | 52 | 27 | 60 | 22 | 46 | 63 |
| **4. Sparse NCCL** | 68 | 46 | 22 | 13 | 42 | 13 | 20 | 48 |
| **5. NCCL M2N** | 5 | 4 | 1 | 1 | 3 | 1 | 2 | 3 |
| **6. RDMA/WeightBridge/Connex** | 604 | 224 | 380 | 171 | 317 | 116 | 203 | 401 |
| **7. sparse_disk / 存储卸载** | 31 | 4 | 27 | 6 | 6 | 19 | 9 | 22 |
| **合计** | **887** | **374** | **513** | **239** | **463** | **185** | **310** | **577** |

> *统计口径注*：① 第 6 类初筛包含部分广义 PD 调度、多后端 KV 连接器及周边测试重构；下文深度剖析已进一步严格剔除纯粹 CI/MyPy/文档构建噪声，并按实际“传输层 vs 数据面/存储层”归属予以精准呈现。② `vllm#70454`、`vllm#68043` 等仅在正文被引用为关联前置的条目不计入本期统计。

### 1.3 上期（2026-11-27）重点跟踪项进展复盘

| 跟踪条目 | 所属领域 | 本期更新情况 | 最新核验结论 |
| :--- | :---: | :---: | :--- |
| [vllm#69590](https://github.com/vllm-project/vllm/issues/69590) | RL 容错架构 RFC | **实质推进**（Open） | 12-03 更新，细化 4 步 RL 容错生命周期并关联多项已合入前置 PR（`#64335` 等） |
| [vllm#68366](https://github.com/vllm-project/vllm/pull/68366) | Sparse NCCL / MegaMoE | **重大重构**（Draft） | 12-03 转为 Draft 并于 12-04 改名，范围大幅收窄为 B300 DeepSeek-V4.1-Flash 启用 FlashInfer `NVLinkOneSided (Joint)` MoE |
| [vllm#60843](https://github.com/vllm-project/vllm/pull/60843) | RDMA / NIXL 集成 GPU | **持续更新**（Open） | 12-04 更新，实测 2×DGX Spark NIXL PD 传输提速 **12–16×**、TTFT 降 28%–46%【作者报告】 |
| [vllm#69493](https://github.com/vllm-project/vllm/pull/69493) | 消息 IPC / Zygote 启动 | **活跃更新**（Draft） | 12-01 更新，完善线程与 `cuDeviceGetCount` 安全检查及 `SO_PEERCRED` UDS 鉴权 |
| [vllm#63822](https://github.com/vllm-project/vllm/pull/63822) | 多模态编码缓存压缩 | **活跃推进**（Open） | 12-04 更新，显式界定聚合服务零拷贝门槛（`<2×` 存活字节），`ActiveECConnector` 下禁用重定位以保 RDMA/IPC 地址稳定 |
| [vllm#68065](https://github.com/vllm-project/vllm/pull/68065) | NCCL M2N Packed | **无实质更新**（Draft） | 最后自身更新停留在 `11-21`；本期仅在 `12-03` 被 `#71438` 跨 PR 引用，依赖 `#68043` 尚未解除 |
| [sglang#53445](https://github.com/sgl-project/sglang/pull/53445) | 消息 IPC / SHM 广播 | **持续更新**（Open） | 12-01 更新，按 `/proc/self/ns/net` inode 判别共享网络命名空间，修复多 Pod 共享 `/dev/shm` 回环死锁 |
| [sglang#51722](https://github.com/sgl-project/sglang/pull/51722) | KV-Shard 零同步系列 | **实质更新**（Open） | 12-01 更新，依托 `#47578` 主干合入推进“4步零 `cudaStreamSynchronize`”第 1 步（PP2 吞吐 +5.9%【作者报告】） |
| [sglang#53151](https://github.com/sgl-project/sglang/issues/53151) | AOT KV-Cartridges 缓存 | **持续活跃**（Open） | 12-04 更新讨论，探索脱离运行时计算、从磁盘/内存按需加载静态前缀 KV |
| [sglang#46208](https://github.com/sgl-project/sglang/pull/46208) | NPU IPC 多模态传输 | **持续更新**（Open） | 12-03 更新，通过 `acl.rt.value_write/wait` 与 `_share_npu_` 补齐昇腾零拷贝 IPC 传输 |
| [sglang#51314](https://github.com/sgl-project/sglang/pull/51314) | 稀疏专家权重跳过与预取 | **无更新**（Open） | 最后更新停留在 `11-26`，本期无新活动 |
| [sglang#52881](https://github.com/sgl-project/sglang/pull/52881) | HiCache EGM 跨机内存 | **无更新**（Draft） | 最后更新停留在 `11-25`，本期无新活动 |
| [sglang#51274](https://github.com/sgl-project/sglang/pull/51274) | AMD Kimi-K3.1 IPC DCP8 | **无更新**（Open） | 最后更新停留在 `11-21`，本期无新活动 |

---

## 二、 七大技术领域深度拆解

### 2.1 CUDA/NPU IPC（设备显存句柄共享、IPC 内存池与 P2P 直连）

本领域本期围绕 **多硬件平台（CUDA/ROCm/Ascend NPU/寒武纪 MLU）IPC 边界硬化** 与 **VMM（虚拟内存管理）/IPC 显存预算精准计量** 展开。

1. **[vllm#68578](https://github.com/vllm-project/vllm/pull/68578) `[RL][Weight Transfer] IPC: sync the trainer before an unpacked send on one rank`**  
   - **状态**：`Merged` ｜ **作者**：`hao-aaron` ｜ **时间**：创建 `11-19 12:26` / 合并 `12-01 15:24`（UTC+8）  
   - **传输机制（控制/传输层）**：修复单 rank 训练侧未打包（unpacked）IPC 发送时的同步竞态——原代码仅在多 rank 句柄 `all_gather` 内部调用设备同步，单卡直接提前返回导致推理端拿到尚未落盘写入的陈旧显存内容。现将 `torch.accelerator.synchronize()` 前置至 `_send_unpacked` 中句柄打包广播之前执行。  
   - **数据面优化**：无；属于纯流序屏障与 IPC 句柄安全性修正。  
   - **测试与性能**：扩展 `test_ipc_trainer_send_weights_drives_client_in_order` 单测（模拟 GPU sleep 1s 后写权重并断言顺序一致性），无额外延迟开销声明【作者报告】。

2. **[vllm#70532](https://github.com/vllm-project/vllm/pull/70532) / [vllm#70533](https://github.com/vllm-project/vllm/pull/70533) / [vllm#70534](https://github.com/vllm-project/vllm/pull/70534) `Preload / weight_cache 重构三连发`**  
   - **状态**：全部 `Merged` ｜ **作者**：`Isotr0py` ｜ **时间**：均创建于 `11-29 02:50`，分别合并于 `11-30 14:11`、`11-30 14:17`、`12-01 10:40`（UTC+8）  
   - **传输机制（控制/传输层）**：精简 `vllm preload` 守护进程的 rank 映射追踪（改为连续全局 rank 区间 `divmod` 计算）；消除多 rank 安装共享 `FLASHINFER_CUBIN_DIR` 时的 `.tmp` 文件竞态（抽离 `atomic_write_bytes`）；正式移除内部 `"peer_cache"` 加载格式及 `PeerModelLoader`，统一改由 `SeedConfig.seed_weights` 驱动 `load_peer_model()`，净删代码 218 行。  
   - **数据面优化**：将编译缓存打包简化为无 manifest 的单遍 tar 流，配合后续 `#70786` 实现快启数据路径收敛。  
   - **测试与性能**：属于 4 部曲重构系列的前 3 项，通过配套单元与 CI 验证【作者报告】。

3. **[vllm#68138](https://github.com/vllm-project/vllm/pull/68138) `[Bugfix][Distributed] Account for PCIe IPC workspace before KV sizing`**  
   - **状态**：`Open` ｜ **作者**：`Super262` ｜ **时间**：创建 `11-17 18:54` / 更新 `12-04 04:20`（UTC+8）  
   - **传输机制（控制/传输层）**：将 FlashInfer PCIe IPC AllReduce 工作区的分配时机提前至 KV Cache 显存 profiling 之前，使 IPC slab 与调优缓冲被准确计入非 KV 显存预算，修复后续 CUDA Graph 捕获时的 OOM 崩溃（Fixes `#67521`）。本期于 12-03 force-push `ad39a31` 更新分支，评论区仅见作者触发 CodeRabbit，尚无原 issue 反馈者 `@Lei-010` 的新版本复测。  
   - **数据面优化**：复用前置剖析阶段建立的 IPC 工作区，仅保留显式 KV 字节配额路径不变。  
   - **测试与性能**：作者在 4×RTX PRO 6000 Blackwell Workstation（97,887 MiB）上验证 Qwen3-8B TP4（utilization 0.98）：KV 预算由触发 OOM 的 88.02 GiB 准确收敛至 86.45 GiB 并成功完成 capture 与推理【作者报告，尚未见第三方复现】。

4. **[vllm#71638](https://github.com/vllm-project/vllm/issues/71638) `[RFC]: Auto-enable FlashInfer PCIe IPC all-reduce for small messages...`**  
   - **状态**：`Open`（RFC Issue） ｜ **作者**：`aagallo` ｜ **时间**：创建 `12-04 00:54` / 更新 `12-04 01:04`（UTC+8）  
   - **传输机制（控制/传输层）**：提议在单机、无 NVLink 的纯 PCIe 多卡主机（如 RTX PRO 6000 / 6000D 工作站）探测到全对全 CUDA Peer Access 时，无需手动配置 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`，自动为小包开启 PCIe IPC AllReduce。  
   - **数据面优化**：按消息大小自动切换小包路由至 PCIe IPC，大包仍回退现有路径。  
   - **测试与性能**：RFC 讨论阶段，前置安全护栏 [vllm#65192](https://github.com/vllm-project/vllm/pull/65192) 已合并。

5. **[sglang#48653](https://github.com/sgl-project/sglang/pull/48653) `[Feat] [MLU] platforms: Add tensor IPC support for weight updates`**  
   - **状态**：`Merged` ｜ **作者**：`chenxb002` ｜ **时间**：创建 `11-05 20:13` / 合并 `12-01 10:32`（UTC+8）  
   - **传输机制（控制/传输层）**：消除寒武纪 MLU 在张量权重更新序列化时误触发 CUDA reducer 分支导致 `torch.cuda.get_device_properties()` 报错的问题，为 MLU 平台接入原生设备 Tensor IPC 句柄机制。  
   - **数据面优化**：无；复用现有序列化张量传输格式。  
   - **测试与性能**：已通过对应平台 PR 检查并合入主干【作者报告】。

6. **[sglang#46208](https://github.com/sgl-project/sglang/pull/46208) `[Feat] [NPU] multimodal: support mm_feature_transport=npu_ipc`**  
   - **状态**：`Open` ｜ **时间**：创建 `10-24 10:03` / 更新 `12-03 15:06`（UTC+8）  
   - **传输机制（控制/传输层）**：抽象出设备无关的 IPC 特征传输核心——控制同步字读写在昇腾 NPU 上分派至 CANN 的 `acl.rt.value_write/value_wait`（64-bit 8 字节对齐），设备显存句柄映射调用 `_share_npu_`/`_new_shared_npu`，并自 KV 预算中划拨 `SGLANG_MM_FEATURE_CACHE_MB` 作为有界 IPC 内存池，消除 NPU 多模态特征经由 CPU 往返拷贝。  
   - **数据面优化**：与 CUDA 版本共用 `BaseMultimodalProcessor` 有界池与零拷贝槽位复用逻辑。  
   - **测试与性能**：持续迭代更新中，待 NPU 实机 CI 验证。

7. **[sglang#44448](https://github.com/sgl-project/sglang/pull/44448) `[Fix] [NVIDIA] allreduce: Stage VMM graph inputs in CustomAllreduce instead of IPC-registering them`**  
   - **状态**：`Open` ｜ **作者**：`adi-suresh01` ｜ **时间**：创建 `10-15 16:45` / 更新 `12-04 01:49`（UTC+8）  
   - **传输机制（控制/传输层）**：当无 NVLink 的 PCIe 主机启用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 时，CUDA Graph 输入张量由 `cuMemCreate`（VMM）分配，legacy `CustomAllreduce` 调用 `cudaIpcGetMemHandle` 直接崩毁进程。12-04 作者 rebase 解决冲突并新增 4 项提交，通过暂存拷贝代替对 VMM 图输入直接做 IPC 注册。  
   - **数据面优化**：新增 VMM 图形池输入显式 staging 拷贝与单测加固。  
   - **测试与性能**：已在 2×RTX PRO 6000 Blackwell（sm_120 PCIe 无 NVLink）上复现定位并完善自动化测试【作者报告】。

8. **[sglang#41530](https://github.com/sgl-project/sglang/pull/41530) `[Feat] [NPU] ple: Support embedding offload with UVA`**  
   - **状态**：`Merged` ｜ **作者**：`sherdavincl9` ｜ **时间**：合并 `11-30 11:09`（UTC+8）  
   - **传输机制（控制/传输层）**：在昇腾 NPU 上基于统一虚拟地址空间（UVA）实现稀疏 Embedding（PLE）主机-设备跨区直接寻址卸载。  
   - **数据面优化**：避免整表显存驻留，支持 NPU 侧直接按需访问主机端嵌入页表。

> *注*：上期重点关注的可通过 NVLink Fabric Handles 实现跨机共享主机内存池的 [sglang#52881](https://github.com/sgl-project/sglang/pull/52881)（HiCache `egm` 后端）本期无任何更新。

---

### 2.2 消息 IPC（控制面 ZMQ / UDS / 共享内存队列与多进程启动）

1. **[vllm#68476](https://github.com/vllm-project/vllm/pull/68476) & [vllm#71252](https://github.com/vllm-project/vllm/pull/71252) `Rust 前端（vllm-rs）SHM 多模态缓存落地与跨平台修复`**  
   - **状态**：均已 `Merged` ｜ **作者**：`Isotr0py` / `chenzl25` ｜ **时间**：`#68476` 合并 `11-30 20:57`；`#71252` 创建 `12-02 15:52` / 合并 `12-02 16:43`（UTC+8）  
   - **传输机制（控制/传输层）**：为 Rust 前端接入基于 POSIX 共享内存（SHM）的多模态预处理器缓存；`#71252` 次日迅速修复 macOS 上 SHM 对象名限长 31 字节导致 48 字节 `vllm-mm-shm-{uuid}` 启动报错（`os error 63`）的缺陷，对齐为 Python 一致的 30 字符 `vllm_mm_<b64url>`。  
   - **数据面优化**：当前优先支持跳过预处理阶段序列化拷贝，媒体解码跳过预留至后续 PR。  
   - **测试与性能**：Rust `vllm-shm-object-storage` 与 macOS shm 用例通过【作者报告】。

2. **[vllm#70786](https://github.com/vllm-project/vllm/pull/70786) `[Fast Start] Support DP-shared pinned Qwen4Exp PLE tables in preload daemon`**  
   - **状态**：`Merged` ｜ **作者**：`Isotr0py` ｜ **时间**：创建 `11-30 18:06` / 合并 `12-01 11:30`（UTC+8）  
   - **传输机制（控制/传输层）**：利用 `/dev/shm` 与文件描述符跨进程传递（`MemfdStorageEntry` FD adoption），让 `vllm preload` 与 `ipc_cache` 支持同节点多 DP 守护进程及工作进程以零拷贝方式共享同一份锁页物理内存中的 `Qwen4Exp` PLE 表，同时保留单 worker 独立重启与生命周期隔离。  
   - **数据面优化**：按每节点、每 TP 分片仅保留一份物理表，避免为每个 DP rank 重复建立私有 `memfd` 造成主机内存倍增。  
   - **测试与性能**：已通过并发/生命周期校验测试合并【作者报告】。

3. **[vllm#69493](https://github.com/vllm-project/vllm/pull/69493) `[Perf][Startup] Add opt-in Linux zygote multiprocessing method`**  
   - **状态**：`Draft` ｜ **时间**：创建 `11-24 06:47` / 更新 `12-01 04:26`（UTC+8）  
   - **传输机制（控制/传输层）**：新增可选启动方式 `VLLM_WORKER_MULTIPROC_METHOD=zygote`：在 CLI 启动初期拉起单线程、无 CUDA 上下文的 `zygote` 守护进程，经带 `SO_PEERCRED` 身份校验的 Unix Domain Socket（UDS）响应 EngineCore/Worker 的 `fork` 请求，避免三层串行 `spawn` 重复导入 PyTorch/vLLM。通过 `threading.enumerate()` 与动态 `RTLD_NOLOAD` 调用 `cuDeviceGetCount` 严防携带 CUDA 状态或异步线程发生 `fork` 死锁。  
   - **数据面优化**：在派发子进程前执行 `gc.freeze()` 冻结共享 Python 堆页以最大化写时复制（CoW）内存复用。  
   - **测试与性能**：处于 Draft 审校打磨阶段。

4. **[vllm#70054](https://github.com/vllm-project/vllm/issues/70054) `[Bug]: Rust frontend (vllm-rs) silently hangs on unbounded ZMQ input send...`**  
   - **状态**：`Open`（高危 Bug） ｜ **作者**：`priestess-bot` ｜ **时间**：创建 `11-26 14:27` / 更新 `12-04 10:24`（UTC+8）  
   - **传输机制（控制/传输层）**：指出 Rust 前端 `vllm-engine-core-client` 对 ZMQ `RouterSendHalf` 执行无界（unbounded）异步发送等待（`.await`），一旦后端 `EngineCoreProc` 卡死或异常，发送协程永久挂起却从未触发 `close_registries` 将客户端置为不健康状态，导致容器探测接口 `/health` 持续返回 `200 OK`、流量持续被路由至“假死”实例。  
   - **数据面优化**：无；需补充发送超时与健康状态联动机制。

5. **[sglang#53445](https://github.com/sgl-project/sglang/pull/53445) `[Fix] shm_broadcast: Only use the local reader when ranks share a network namespace`**  
   - **状态**：`Open` ｜ **时间**：创建 `11-27 07:35` / 更新 `12-01 05:34`（UTC+8）  
   - **传输机制（控制/传输层）**：修复云原生容器中常见跨 Pod 死锁（Fixes `#53309`）：当两个 Pod 共享宿主 `/dev/shm` 但拥有各自独立网络命名空间时，`in_the_same_node_as` 会误判彼此为本地读端，进而尝试通过 `127.0.0.1` 回环 ZMQ 握手并在 `wait_until_ready` 永久挂死。新增读取 `/proc/self/ns/net` inode 并通过组内 all-gather 校验网络命名空间一致性。  
   - **数据面优化**：无；属控制面节点拓扑判别补丁。

6. **[sglang#53435](https://github.com/sgl-project/sglang/pull/53435) `[Fix] CPU: Unlink shared memory after mapping`**  
   - **状态**：`Merged` ｜ **作者**：`yuchengliu1` ｜ **时间**：合并 `11-27 17:24`（UTC+8）  
   - **传输机制（控制/传输层）**：在共享内存 `mmap` 映射完成后立即执行 `unlink`，防止 CPU 推理进程异常退出导致 `/dev/shm` 句柄泄露残存。

---

### 2.3 Dense NCCL（常规集合通信、Custom AllReduce、Overlap 与无 P2P 替代路线）

本期 Dense NCCL 是两社区最具突破性的技术交锋区之一：vLLM 重点打通 **PP 复制引擎替代 SM 广播** 与 **无 P2P PCIe 多方案并行探索**；SGLang 则在 **SM90/SM107/gfx1250 通信核实测反推**、**模板统一化重构** 及 **通信器显存清理** 上大量合入。

#### 2.3.1 跨社区专题：无 P2P PCIe 主机与消费卡 AllReduce 优化（获独立复现）

1. **[vllm#69979](https://github.com/vllm-project/vllm/pull/69979) & [vllm#69933](https://github.com/vllm-project/vllm/issues/69933) / [sglang#54159](https://github.com/sgl-project/sglang/pull/54159) `PinnedHostAllReduce`（同作者跨项目方案）**  
   - **状态**：全部 `Open` ｜ **作者**：`LDD19` ｜ **时间**：`vllm#69933` `11-25 23:20` -> `12-01 19:15`；`vllm#69979` `11-26 03:49` -> `12-03 09:03`；`sglang#54159` `11-30 23:01` -> `11-30 23:46`（UTC+8）  
   - **传输机制（控制/传输层）**：面向单机 TP=2、无 P2P 的消费级 PCIe 显卡（RTX 3080/3090/4090 或 IOMMU 转换隔离主机），绕过 NCCL SHM 多跳代理线程，改由双方共用一块锁页（pinned）设备映射主机内存缓冲区完成全规约，完全支持 CUDA Graph 捕获（vLLM 侧需显式开启 `VLLM_ALLREDUCE_USE_PINNED_HOST=1`）。  
   - **数据面优化**：小消息采用 NCCL LL 风格单核同步与 flag 协议（SGLang 侧进一步细分为 `<=16KB` LL 行、`<=48KB` flag、`<=2MB` D2H+Kernel 及 `>2MB` copy-engine AllGather+Add），双方均在 FP32 中累加一次舍入以保证与 NCCL 双卡求和**逐比特对齐（bitwise equal）**。  
   - **测试与性能**：  
     - **【作者报告】**：2×RTX 3080 PCIe Gen4 上 `16 KB ~ 2 MB` AllReduce 延迟较 PyNccl 降低 **1.26× ~ 2.99×**；Qwen3.6-27B-FP8 TP=2 端到端实测 TPOT 在并发 c1 降低 **4.7%**、c8 降低 **7.4%**，输出吞吐提升 **8.3%**；61.2 万次调用与 NCCL 零比特差异，GSM8K 精度持平（0.6285 vs 0.6315）。  
     - **【独立验证】**：在 [vllm#69979](https://github.com/vllm-project/vllm/pull/69979) 评论区，社区开发者 `@mercant1982` 独立拉取分支完成 **CPU Gloo 单元模拟与逐比特对齐验证**（在消费级真实硬件链路外确认了算法逻辑与数值一致性）。

2. **[vllm#70861](https://github.com/vllm-project/vllm/issues/70861) / [vllm#70871](https://github.com/vllm-project/vllm/pull/70871) / [vllm#70872](https://github.com/vllm-project/vllm/pull/70872) `8×L4 无 P2P 调优与 Host-Staged 大包 AllReduce`**  
   - **状态**：均 `Open` ｜ **作者**：`TensorRaya`（`#70861`/`#70872`）、`Prudhvivuda`（`#70871`） ｜ **时间**：创建 `12-01 01:23 ~ 02:43`，更新至 `12-04 03:23`（UTC+8）  
   - **传输机制（控制/传输层）**：针对 8×NVIDIA L4 等无 P2P 多卡 PCIe 服务器：`#70861` 揭示 NCCL 对小包默认选用 `Tree/Simple`（8 KB 耗时 108 µs），而手动锁定 `NCCL_ALGO=Ring NCCL_PROTO=LL,Simple` 可将延迟压至 33 µs（降幅 >3×）且不损伤 Prefill 带宽；`#70872` 新增 `HostStagedAllReduce`（`VLLM_ALLREDUCE_USE_HOST_STAGED=1`），专攻非 CUDA Graph 下的 2–64 MiB 大消息，通过单段共享锁页主机内存直接做 Reduce-Scatter + All-Gather。  
   - **数据面优化**：与 `#69979` 互补（`#69979` 专攻 TP=2 全区间及捕获路径，`#70872` 默认面向 `world_size >= 8` 非捕获 Prefill 大块），同样采用 FP32 单次舍入保证多 rank 位一致。  
   - **测试与性能**：8×L4 上对多并发短解码与 Prefill 参数调优和分块主机中转验证进行中【作者报告】。

3. **[sglang#53590](https://github.com/sgl-project/sglang/pull/53590) `[Feat] custom-all-reduce: Add a pair all-reduce for 4 PCIe GPUs on two switches`**  
   - **状态**：`Open` ｜ **作者**：`syang-genai` ｜ **时间**：创建 `11-28 00:18`（UTC+8）  
   - **传输机制（控制/传输层）**：针对常见双 PCIe Switch 四卡服务器（GPU 0-1 同交换机、2-3 同交换机，跨交换机经 CPU Root Complex、无 NVLink），消除 NCCL Ring 两次跨 Root Complex 的高延迟惩罚，实现分层 IPC P2P 存储直写核 `pcie_pair_all_reduce.cuh`（以 `st.release.sys` 与每 CTA 64-bit epoch 保证 CUDA Graph 安全）。  
   - **数据面优化**：3 步分层聚合（Switch 内 Reduce-Scatter → 跨 Switch 对位互换 → Switch 内 All-Gather；`<=2` 行更可压缩为 2 步 one-shot），规避无谓跨根总线拥塞。  
   - **测试与性能**：作者测得 4×A100 80GB PCIe 上 NCCL 4-GPU AR 在 10 KB 耗时 35 µs、61 KB 耗时占 DeepSeek-V4.1-Flash 解码步 17%–24%；新核基线与端到端收益正在评测【作者报告】。

#### 2.3.2 常规集合通信与硬件内核演进

4. **[vllm#70919](https://github.com/vllm-project/vllm/pull/70919) `[Perf][PP] Move sampled-token broadcast to copy engines to avoid SM contention...`**  
   - **状态**：`Merged` ｜ **作者**：`xsxszab` ｜ **时间**：创建 `12-01 07:19` / 合并 `12-04 09:40`（UTC+8）  
   - **传输机制（控制/传输层）**：继点对点异步通信迁移之后，将流水线并行（PP）每步的 `sampled-token` 与 `draft-token` 广播同步从常驻占用 SM 的 NCCL kernel 切换为 CUDA Copy Engine（`memcpy_async`）+ 流内存等待原语，彻底避免在非末尾 PP 阶段与打满全卡 SM 的 Prefill GEMM 产生双波次资源争抢。  
   - **数据面优化**：无；属通信硬件执行引擎重映射。  
   - **测试与性能**：B300 PP4 上实测 DeepSeek-R1-0528 NVFP4 与 DeepSeek-V3.2 FP8 的 Prefill 密集型吞吐提升 **2.5%–3.0%**、平均 TTFT 下降 **2.5%**，且低并发解码（c1/c4）零退化【作者报告】。

5. **[vllm#64335](https://github.com/vllm-project/vllm/pull/64335) / [vllm#65192](https://github.com/vllm-project/vllm/pull/65192) / [vllm#70341](https://github.com/vllm-project/vllm/pull/70341) `RL 通信器回收、PCIe 拓扑拦截与稀疏钩子解耦`**  
   - **状态**：均已 `Merged` ｜ **合并时间**：`#64335` (`11-28 11:38`)、`#70341` (`11-28 10:31`)、`#65192` (`12-02 17:39`)（UTC+8）  
   - **传输机制（控制/传输层）**：`#64335` 修复训练侧断线重连重新初始化权重引擎时直接覆盖 `model_update_group` 导致旧 `PyNcclCommunicator` 显存永久泄漏的顽疾（初始化前强制调用 `shutdown()` 销毁前任）；`#70341` 在 `SparseNCCL*WeightTransferEngine` 暴露 `_init_process_group` 等钩子便于昇腾 `vllm-ascend`（`SparseHCCL*`）无缝复用上层调度；`#65192` 在开启 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` 但缺乏全连接 Peer Access 时于启动前抛出明确拓扑报错。

6. **[vllm#71690](https://github.com/vllm-project/vllm/issues/71690) & [vllm#71429](https://github.com/vllm-project/vllm/issues/71429) `两起生产级高危故障报告`**  
   - **状态**：均 `Open` ｜ **时间**：`#71429` `12-03 07:09`；`#71690` `12-04 05:11`（UTC+8）  
   - **传输机制（控制/传输层）**：  
     - `#71690`（8×B200 SM100 TP8，Qwen3.5-397B）：当 NVSwitch 多播绑定返回 `CUDA_ERROR_ILLEGAL_STATE` 时，vLLM 自动从 `backend=mnnvl` 回退到 `backend=trtllm`，随后产生全量 `NaN`/感叹号乱码（经排查疑似该环境下 `trtllm` 集合通信核损坏输出），用户强烈要求增加显式禁用回退或明确告警策略；  
     - `#71429`（MI250X TP8，Batch-Sharded Sampling）：配置环境变量 `NCCL_COMM_BLOCKING=0` 非阻塞模式时，`PyNcclCommunicator.all_to_all_single` 的分组 `ncclSend`/`ncclRecv` 立即抛出 `RuntimeError: NCCL error: NCCL operation in progress`。

7. **[sglang#51146](https://github.com/sgl-project/sglang/pull/51146) `[Perf] [NVIDIA] allreduce: Stop auto-enabling FlashInfer AllReduce Fusion on SM90`**  
   - **状态**：`Merged` ｜ **作者**：`Smallfu666` ｜ **时间**：创建 `11-18 11:29` / 合并 `11-28 19:18`（UTC+8）  
   - **传输机制（控制/传输层）**：经过在 Hopper（4×/8×H200）上的实测复盘，SGLang 自 `#35735` 引入 push/pull 自定义 AllReduce 后，此前默认在 SM90 启用 FlashInfer AR+Residual+RMSNorm 融合反而成为性能负优化——在 Qwen3.6-35B-A3B TP8 低并发（c1-c4）输出吞吐慢 **4.9%**，在 DeepSeek-V3.1 TP8 c64 慢 **8.2%**。本 PR 将 SM90 恢复为默认使用 Custom AR + 融合 Add-RMSNorm，仅在 SM100 自动开启 FlashInfer AR Fusion。  
   - **数据面优化**：将通信与 Norm 算子重新解耦回退，消除跨架构过时启发式规则对算子调度的反向拖累。

8. **[sglang#52087](https://github.com/sgl-project/sglang/pull/52087) & [sglang#52632](https://github.com/sgl-project/sglang/pull/52632) `融合 AllReduce 统一 Push/Pull 模板与 SM107 2MB 调优`**  
   - **状态**：均已 `Merged` ｜ **作者**：`DarkSharpness` / `willhu-jpg` ｜ **时间**：`#52632` 合并 `11-27 15:59`；`#52087` 合并 `11-30 16:55`（UTC+8）  
   - **传输机制（控制/传输层）**：`#52087` 将全库分散在各模型（MiniMax M3、DSv4 mHC、Qwen4、Kimi K3、Beam、Gemma 4）的多套融合 AllReduce 核统一收归至 `sgl_kernel/distributed/{push,pull}/` 双通信模板（Lamport push 与 NVLS pull）；`#52632` 则将 Kimi-K3.1 在 SM107（VR200 TP8）上的 1-shot push 与 NVLS 2-shot pull 切换阈值从 512 KiB 提高到 **2 MiB**。  
   - **数据面优化**：通过模板化 `Prologue/Epilogue` 统一封装 Load、MoE FinalizeSum 与 RMSNorm 融合路径。  
   - **测试与性能**：VR200（SM107）Kimi K3.1 Pro TP8/DCP8/EP2 实测 8/16/24/36 并发解码轮次耗时下降 **4.3%–7.9%**，其中 80–280 latent rows 的联合延迟由 30.8~36.3 µs 降至 **16.9~21.8 µs**；GSM8K 准确率 97.65% 持平主干【作者报告】。

9. **[sglang#54285](https://github.com/sgl-project/sglang/pull/54285) / [sglang#54732](https://github.com/sgl-project/sglang/pull/54732) / [sglang#49339](https://github.com/sgl-project/sglang/pull/49339) / [sglang#50910](https://github.com/sgl-project/sglang/pull/50910) / [sglang#51894](https://github.com/sgl-project/sglang/pull/51894) `AMD ROCm 全线通信突破`**  
   - **状态**：全部 `Merged` ｜ **合并时间**：`12-02 16:59` 至 `12-04 06:54`（UTC+8）  
   - **核心拆解**：  
     - **传输层**：`#54285` 在 gfx1250（MI455X）单机 SPX 2/4 卡组默认启用 `CustomAllReduceV2`（`carv2`）并补齐 `inbox` 小包与自定义 AllGather；`#54732` 将扩散模型 TP 组也从返回错误数值 sums（余弦相似度跌至 0.52）的 legacy AR 切换至 `carv2`；`#49339` 让 ROCm `CustomAllreduce` 兼容 `expandable_segments:True` VMM 内存池（配合 [vllm#61848](https://github.com/vllm-project/vllm/pull/61848) 推进 RDNA4 PCIe 自定义 AR）；`#50910` 将 FLUX.2-dev 2-rank SP 序列并行 K/V 交换由两次 25 MB RCCL AllGather（合计占单步 GPU 时间 18.5%）替换为 **设备 IPC 直拷 + 1-element AllGather 定序**，单次传输耗时从 446 µs 锐减至 9.8 µs【作者报告】；`#51894` 在 ROCm `--dcp-size == --tp-size` 时直接让 DCP 复用 TP 通信器组，消除重复 RCCL 与通信工作区分配。  
     - **数据面优化**：`#51894` 在 Kimi-K3.1 TP8/DCP8 上直接省出 **+12.7% KV Cache 显存池**【作者报告】。

10. **[sglang#52076](https://github.com/sgl-project/sglang/pull/52076) & [sglang#51966](https://github.com/sgl-project/sglang/pull/51966) `消除多余 PyNccl 通信器驻留与初始化延迟`**  
    - **状态**：均已 `Merged` ｜ **合并时间**：`#51966` (`12-01 23:57`)、`#52076` (`12-02 14:53`)（UTC+8）  
    - **传输机制（控制/传输层）**：`#52076` 修复 `weight_cache` 守护进程完成权重导出后仍保留从未使用的 PyNccl 通信器及显存缓冲的问题，在服务就绪前统一销毁，B200 TP2/4/8 实测**每卡释放 630 MiB 显存**【作者报告】；`#51966` 在扩散推理多卡冷启中将 `CudaCommunicator` 改为**懒加载首次 AllReduce 时初始化**（省去多组冗余 `ncclCommInitRank` 各 2–2.7s）、提前统一建好 Peer Access 与锁持共享 NVML/DiT 拷贝，大幅压缩启动关键路径。

11. **[sglang#54330](https://github.com/sgl-project/sglang/pull/54330) & [sglang#54048](https://github.com/sgl-project/sglang/issues/54048) / [sglang#54107](https://github.com/sgl-project/sglang/pull/54107) `Blackwell MNNVL 扩区与 TorchCompile+EP 崩溃修复`**  
    - **状态**：均 `Open` ｜ **更新时间**：`12-04 05:04` ~ `12-04 08:06`（UTC+8）  
    - **技术要点**：`#54330` 发现 Blackwell（4×B300）上当集群 `TMPDIR` 超过 ~60 字符时，FlashInfer `SymmDeviceMemory` 的 `AF_UNIX` 套接字路径超越 107 字节上限而**静默回退**导致整机失去 MNNVL 融合加速，同时扩大 MNNVL Prefill 捕获阈值（超过 2048 tokens 仍保持比 `carv2`/NCCL 高 1.05×–1.76× 速度优势【作者报告】）；`#54048`/`#54107` 修复 `--enable-torch-compile` 叠加 DP Attn+EP 时 `torch.accelerator.current_stream()` 返回泛型 `torch.Stream` 缺少 `.cuda_stream` 导致的 `PyNcclCommunicator.reduce_scatter` 崩溃，改用 `.native_handle` 并注册变长集合通信自定义算子。

---

### 2.4 Sparse NCCL（MoE All-to-All、DeepEP、EPLB/LPLB 与弹性扩缩容）

1. **[vllm#58375](https://github.com/vllm-project/vllm/pull/58375) `Add Mooncake EP all-to-all backend`**  
   - **状态**：`Merged` ｜ **作者**：`UNIDY2002` ｜ **时间**：创建 `09-23 22:25` / 合并 `11-28 04:43`（UTC+8）  
   - **传输机制（控制/传输层）**：正式将 `mooncake_ep` 并入 vLLM 模块化 A2A 后端注册表，新增 Mooncake EP CUDA 通信管理器与可插拔依赖探测，实现与 DeepEP、NIXL-EP 并列的独立通信通道。  
   - **数据面优化**：通过 `MooncakeEPPrepareAndFinalize` 对接 `FusedMoEKernel` 的 Token 分发（dispatch）与合并（combine）流水。  
   - **测试与性能**：作者在 2×H20（Mooncake 0.3.13.post1）通过 `test_mooncake_ep.py` 6 项正确性测试【作者报告】。

2. **[vllm#70564](https://github.com/vllm-project/vllm/pull/70564) `[Perf][MoE] Bootstrap FlashInfer's CuTeDSL megakernels over the EP group's CPU process group`**  
   - **状态**：`Merged` ｜ **时间**：创建 `11-29 10:02` / 合并 `12-03 15:49`（UTC+8）  
   - **传输机制（控制/传输层）**：明确按内核划分引导通道——将 `flashinfer_moe_ep_cutedsl`（覆盖 SM90/SM100/SM103/SM107）在初始化时的一次性 NVSHMEM ID 广播切换至 EP 组的 **CPU Process Group（Gloo）**，彻底避免为此永久保留一个只使用一次却占据数百 MB 显存的 GPU NCCL 通信器；而 DeepGEMM MegaMoE 仍保留设备通信组。  
   - **数据面优化**：无；释放出的显存全额划归 KV Cache 池。  
   - **测试与性能**：8×H200 DeepSeek-V4-Pro（TP8+EP8）实测每卡 KV Cache 增加 **+526 MiB**（29,255 -> 30,189 tokens，温度 0 输出一致）；4×B200 DeepSeek-V4-Flash 实测每卡增加 **+632~+638 MiB**【作者报告】。

3. **[vllm#69998](https://github.com/vllm-project/vllm/pull/69998) `[Kimi K3][Specialized decode] Low-latency TP8 x DCP8 and DCP16 decode paths, wide steps to 480 rows, hybrid EpMoe schedule`**  
   - **状态**：`Merged` ｜ **时间**：创建 `11-26 05:34` / 合并 `12-03 07:07`（UTC+8）  
   - **传输机制（控制/传输层）**：整合多项专项 PR，默认启用 DCP16 单请求稀疏解码 `P` 交换与合并收尾优化、TP8×DCP8 双分块批量交换及 multicast all-reduce，并将低延迟 DSA/KDA/target-logits gather 与混合 `EpMoeLayer` 调度通过开关接入。  
   - **数据面优化**：将特化解码步宽从 320 行放宽至 **480 行**、把 front GEMM 融进 gate/up，并支持 4-CTA 局部 top-k 与 2-row `DcpValue` 合并。  
   - **测试与性能**：默认无旗标开启项均已通过比特对齐单测或 GSM8K 并发 96 对比回归测试【作者报告】。

4. **[vllm#71076](https://github.com/vllm-project/vllm/pull/71076) & [vllm#68606](https://github.com/vllm-project/vllm/pull/68606) / [vllm#70258](https://github.com/vllm-project/vllm/pull/70258) / [vllm#70343](https://github.com/vllm-project/vllm/pull/70343) / [vllm#71423](https://github.com/vllm-project/vllm/pull/71423) / [vllm#71302](https://github.com/vllm-project/vllm/pull/71302) `EPLB 与 Elastic EP 密集修稳`**  
   - **状态**：全部 `Merged` ｜ **合并时间**：`11-27 17:43` 至 `12-04 02:13`（UTC+8）  
   - **传输机制（控制/传输层）**：`#71076` 修复静态 EP 下 `TorchDistGlooStagedEplbCommunicator` 经由 CPU Gloo 中转却在 profiling 阶段空跑 GPU NCCL `all_gather` 预留 ~1.7 GiB 显存、外加重复分配 ~3.45 GiB `profile_buffer` 的重大隐性显存浪费，**B200 实测直接省回 ~5.17 GiB 显存**（KV 空间由 9.29 GiB 恢复至 14.46 GiB）【作者报告】；`#68606` 将异步 EPLB 策略求解迁入常驻子进程避开推理调度主循环抖动；`#71423` 修复 Elastic EP 扩缩容重建 Hopper CuTeDSL 内核时专家偏移未按新 rank 初始化的精度崩溃（4×H100 扩缩容 GSM8K 精度由 **16.0% 恢复至 66.4%**【作者报告】）；`#71302` 透传 `defer_finalize` 修复 `TritonExperts` 扩缩容 `500` 报错；`#70258`/`#70343` 打通 ROCm AITER MegaMoE 动态 EPLB 并按单层负载不均阈值触发重排。  
   - **数据面优化**：通过稀疏专家层缓冲复用与常驻重排策略降低动态调度峰值开销。

5. **[vllm#68366](https://github.com/vllm-project/vllm/pull/68366) / [vllm#63335](https://github.com/vllm-project/vllm/pull/63335) / [vllm#68224](https://github.com/vllm-project/vllm/pull/68224) / [vllm#55228](https://github.com/vllm-project/vllm/pull/55228) `在审核心 Sparse 通信与调度进展`**  
   - **状态**：`#68366` `Draft`；其余 3 项 `Open` ｜ **更新时间**：`12-03 10:22` ~ `12-04 10:35`（UTC+8）  
   - **核心拆解**：`#68366` 在 12-04 收窄定型为 DeepSeek-V4.1-Flash B300 上启用 FlashInfer 单边通信 `NVLinkOneSided (Joint)` MoE（保留一份专家变换权重，Attention/路由/mHC 走原生路径，正对 8×B300 EP8 开展全量验证）；`#63335` 窗口内推进 3 次提交至 `12-04 09:39`，通过有界 CUDA IPC arena 与生成期租约实现跨进程投机解码特征零冗余传输；`#68224` 窗口内连推 6 个 commit，使 DeepGEMM 直接消费 DeepEP 展开后的 FP8/FP4 行张量（DeepEP v2 12 项契约单测与 6 项工作区单测通过，待 GPU 端集成【作者报告】）；`#55228` 已完成 rebase，禁止对 EPLB 托管模型直接重载/刷新权重防布局错乱。

6. **[sglang#50975](https://github.com/sgl-project/sglang/pull/50975) `[Feat] [NPU] moe: Support lplb on npu`**  
   - **状态**：`Merged` ｜ **作者**：`zhaozx-cn` ｜ **时间**：创建 `11-17 16:15` / 合并 `11-29 17:20`（UTC+8）  
   - **传输机制（控制/传输层）**：在昇腾 NPU 上为 LPLB（线性规划负载均衡器）专门新建独立的 EP 通信组供 `LPLBSolver` 使用，避免在通信过程中导致 DeepEP 挂死。  
   - **数据面优化**：实现 `npu_solver` 的 `prep_lp_inputs`、`solve_ipm`、`dispatch_probability` 等核心线性规划与概率 Token 重分发接口。  
   - **测试与性能**：DeepSeek-Coder-V2-Lite-Instruct TP8 + 16 冗余专家 GSM8K（50题）准确率 0.88（优于基线 0.86）【作者报告】。

7. **[sglang#52236](https://github.com/sgl-project/sglang/pull/52236) `[Perf] deepep: tune intranode dispatch and combine SMs on single-node SM100`**  
   - **状态**：`Open` ｜ **作者**：`Zhuofeng-Li` ｜ **时间**：创建 `11-22 14:39` / 更新 `12-04 10:11`（UTC+8）  
   - **传输机制（控制/传输层）**：经 Maintainer `@BBuf` 评论审校后，作者于 12-03 将单机 8 卡无 Two-Batch Overlap 下把机内 DeepEP dispatch/combine SM 占用从 20 调高至 64 的规则**严格限定在 B200（`sm_100` 计算能力 `(10,0)`）上生效**，防止非 B200 SM10x 设备异常退化。  
   - **数据面优化**：提高机内稀疏分发/合并并发通道数，压低 MoE 通信尾延迟。  
   - **测试与性能**：8×B200 GLM-5.3 8K/1K c64 实测每卡吞吐从 3,120.86 升至 **3,459.00 tok/s（+10.83%）**，TTFT P90 从 8.51s 降至 **6.18s（-27.41%）**【作者报告，尚未见第三方复现】。

8. **[sglang#53117](https://github.com/sgl-project/sglang/pull/53117) `[Perf] [AMD] diffusion: Overlap the Ulysses all-to-all with attention over head groups on ROCm`**  
   - **状态**：`Merged` ｜ **作者**：`yichiche` ｜ **时间**：创建 `11-25 20:47` / 合并 `12-03 10:28`（UTC+8）  
   - **传输机制（控制/传输层）**：在 ROCm 扩散模型序列并行中启用多流注意力头分组流水线（`SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS>=2`），解决原路径所有 QKV 与输出 All-to-All 在同一计算流与 Attention 串行阻塞（占 MI355X Wan2.2 步时 22% / 240 ms）的瓶颈。  
   - **数据面优化**：按头组切分细粒度计算-通信双流重叠调度。

---

### 2.5 NCCL M2N（多对多跨组/跨网格权重传输）

1. **[vllm#71384](https://github.com/vllm-project/vllm/pull/71384) `[RL] Use shared load plans for NCCL M2N`**  
   - **状态**：`Merged` ｜ **作者**：`pkousha` ｜ **时间**：创建 `12-03 02:58` / 合并 `12-03 09:13`（UTC+8）  
   - **传输机制（控制/传输层）**：移除 NCCL M2N 私有目标解析器，正式接入来自 `#64418` 的共享接收端 Load Plan。初始化期间先在所有工作 rank 上校验张量投递方案并完成首次 `WeightSource` 全量同步（若失败则将待收权重标记为未完成）；此后每次同步按统一的重加载准备、完整性校验与后处理收尾流程执行。  
   - **数据面优化**：将原本逐层全量物化后再切分加载改为三轨分流直收——格式完全兼容的融合权重直写模型显存（zero-staging），需转换/跨步拷贝的权重复用分块暂存，其余冷门张量流式交由模型自带 loader 处理。  
   - **测试与性能**：在 32×GB200（Qwen3-235B-A22B）实测中，专家权重接收临时缓冲开销由 **454.19 GB/sync 锐减 16 倍**，并覆盖融合权重、混合加载及同图（CUDA Graph）重复同步重放回归【作者报告】。

2. **[vllm#60949](https://github.com/vllm-project/vllm/pull/60949) & [sglang#39990](https://github.com/sgl-project/sglang/pull/39990) `M2N Rank-Local 与 Miles M2N（停滞对照）`**  
   - **状态**：均 `Open` ｜ **更新时间**：`vllm#60949` (`11-30 22:46`)、`sglang#39990` (`12-04 02:54`)（UTC+8）  
   - **核验结论**：经提交历史核验，两项 PR 本期窗口内均 **无新代码 commit 提交**（最近实质代码停留在 10 月上旬/下旬），本期仅因机器人标签（`needs-rebase`）或人工 `run-ci` 标签重跑产生时间更新，已同步单列于第三章旧 PR 清单追踪，暂不列为本期技术推进。

---

### 2.6 RDMA / WeightBridge / Connex（RDMA 通道、TransferEngine/NIXL/Mooncake/MoRI-IO 与 PD 传输）

#### 2.6.1 RL 权重跨节点 RDMA / 对象存储传送

1. **[vllm#68038](https://github.com/vllm-project/vllm/pull/68038) `[RL] Sharded RDT on the load plan`**  
   - **状态**：`Merged` ｜ **作者**：`hao-aaron` ｜ **时间**：创建 `11-17 08:38` / 合并 `12-03 18:52`（UTC+8）  
   - **传输机制（控制/传输层）**：将基于 Ray Direct Transport（NIXL/RDMA）的 Sharded RDT 权重同步引擎整体迁移至 Load Plan（`plan_loads`/`get_boxes`/`get_dest`）与直接重加载，并**彻底删除旧的 `FakeRDTTensor`/dry-run bake 路径与旧版层组传输代码**；改由扁平桶（flat buckets）与盒协议实现生产端与同位消费端拉取。  
   - **数据面优化**：生产端将每桶仅向 NIXL 已注册 Arena 打包一次，使 235B 全量权重每轮同步收敛为有界的 **~231 次** RDMA 拉取（需注意当前首次 sync 计划构建耗时约 18–21s，且 Arena 显存位于 `gpu_memory_utilization` 之外【作者报告】）。

2. **[vllm#57968](https://github.com/vllm-project/vllm/pull/57968) `[RL] Deliver routed experts through shared objects scoped by cache_salt`**  
   - **状态**：`Merged` ｜ **作者**：`aoshen02` ｜ **时间**：创建 `09-21 22:58` / 合并 `12-03 15:17`（UTC+8）  
   - **传输机制（控制/传输层）**：当配置 `AuxOutputConfig.object_key_prefix` 时，推理引擎不再内联回传庞大的路由专家矩阵（`routed_experts`），而是按每个 KV 跨度将其作为不可变对象写入共享对象存储（Mooncake Store），仅向客户端返回按序排列的对象键清单 `aux_objects`（`<prefix>/<salt>/<block_hash>` + tail UUID）。  
   - **数据面优化**：引入 `cache_salt` 实现多 GRPO 采样组间的隔离或同组 Prompt 专家路由结果零冗余共享写入（重复 span 先写者胜出），大幅消减 RL Rollout 跨网络回传带宽。

3. **[vllm#69590](https://github.com/vllm-project/vllm/issues/69590) `[RFC] Fault Tolerance for RL Workloads in vLLM`**  
   - **状态**：`Open`（核心架构 RFC） ｜ **时间**：创建 `11-24 15:54` / 更新 `12-03 22:31`（UTC+8）  
   - **传输机制（控制/传输层）**：定义 4 步 RL 容错全生命周期：探测（`/health_generate` 与 PD 路由探针）→ 安全重试（仅在 RPC 队列、NCCL 通信器 `#64335`/`#64374` 及权重完整性安全时重试）→ 优雅驱逐退出 → 去中心化快速重启追赶同步（涵盖 `CPU offload + checkpoint_engine`、`vllm preload` `ipc_cache`、`modelexpress` 与 `connex`）。  
   - **数据面优化**：按算力规模拆分两条恢复路线——中小池（$G=1\text{–}16$）优先整副本快启追赶，超大规模 EP 域（$G=64\text{–}256$）复用在线弹性 `scale_down_ep` 保活。

#### 2.6.2 vLLM KV / EC / 混合连接器（NIXL、Mooncake、MoRI-IO、UMBP）

4. **[vllm#60025](https://github.com/vllm-project/vllm/pull/60025) `[XPU] Enable UCX ze_ipc for NIXL KV transfer`**  
   - **状态**：`Merged` ｜ **作者**：`zhenwei-intel` ｜ **时间**：创建 `10-05 15:52` / 合并 `12-02 08:18`（UTC+8）  
   - **传输机制（控制/传输层）**：在 XPU Docker 镜像中引入包含 Level Zero IPC（`ze_ipc`）支持的 UCX 版本，并解除 PD 测试脚本中各实例私有 `ZE_AFFINITY_MASK` 隔离（统一可见后改以 `--device-ids` 指定卡），消除跨进程 `zeMemOpenIpcHandle` 拷贝报错（`0x70000003`），让单机 XPU PD 从主机内存中转升级为卡间直接 GPU-to-GPU 传递。  
   - **数据面优化**：无；直接透传现有 NIXL 块布局。  
   - **测试与性能**：8×B60 宿主（4×B60 Qwen3-0.6B）CI 实测通过 TP 1/1、2/1、1/2、2/2 精度验证，TTFT 由原主机中转路径的 **2,865 ms 降至 1,676 ms**【作者报告】。

5. **[vllm#71498](https://github.com/vllm-project/vllm/pull/71498) & [vllm#71317](https://github.com/vllm-project/vllm/pull/71317) `EC Connector NIXL 控制面瘦身与描述符向量化`**  
   - **状态**：均已 `Merged` ｜ **作者**：`grYe99` / `h-avsha` ｜ **合并时间**：`#71317` (`12-03 09:53`)、`#71498` (`12-03 21:00`)（UTC+8）  
   - **传输机制（控制/传输层）**：直击 64 GiB（约 840 万个 8 KiB 块）多模态 Encoder Cache 在编码-PD 分离场景下的两大控制面雪崩——`#71317` 将每份 `XferAck` 携带高达 ~235 MB 的逐块元组列表彻底压缩为仅 **19 字节** 的连续区域布局元信息 `(base_ptr, num_blocks, block_size_bytes, device_id)`，**消费端按布局本地重建**（在 1 编码器服务 7 消费副本的 8×H100 压测中，将 100% 满载的调度器线程解放出来，使整体吞吐暴涨 **2.25× ~ 2.71×**【作者报告】）；`#71498` 则进一步将本地/远端注册构建从 ~147 ns/entry 的 Python 元组循环替换为 **NumPy `(N, 3)` 连续数组**，消除调度线程长达 0.8–2.9 s 的阻塞尖峰与 1.3–2.7 GB 瞬态内存峰值。  
   - **数据面优化**：仅重排描述符元数据序列化形式，NIXL RDMA 数据搬运语义零变化。

6. **[vllm#69369](https://github.com/vllm-project/vllm/pull/69369) / [vllm#70941](https://github.com/vllm-project/vllm/pull/70941) / [vllm#71368](https://github.com/vllm-project/vllm/pull/71368) / [vllm#71513](https://github.com/vllm-project/vllm/pull/71513) `NIXL/Mooncake 混合架构（Mamba/SSM + PP/DCP）演进与退让默认策略回正`**  
   - **状态**：全部 `Merged` ｜ **合并时间**：`12-03 06:38` 至 `12-03 23:19`（UTC+8）  
   - **传输机制（控制/传输层）**：`#69369` 解除 `NixlPushConnector` 对混合 Mamba/SSM PP 与同大小 DCP（rank-to-rank 配对）的禁用限制；`#70941` 将 NIXL 的 Mamba 前缀对齐检查点截断移植至 `MooncakeConnector`。  
   - **数据面优化（关键设计纠偏）**：`#71368`（NIXL）与 `#71513`（Mooncake）同一天紧急合入将 `mamba_checkpoint_backoff` 改为 **默认关闭（opt-in，默认 `false`）**，原因是严格 P/D 部署若默认由 Decode 重算尾部 `[C, N)` token，会破坏 Decode 专有 CUDA Graph 步态并在 DP 下诱发单个 rank 跑 Prefill 拖垮整组同步。

7. **[vllm#66502](https://github.com/vllm-project/vllm/pull/66502) & [vllm#60843](https://github.com/vllm-project/vllm/pull/60843) `异构 KV 池映射与集成 GPU 零拷贝 RDMA`**  
   - **状态**：`#66502` `Merged` (`11-27 11:33`)；`#60843` `Open`（`12-04 00:16` 更新）（UTC+8）  
   - **核心拆解**：  
     - `#66502` 打通常规稀疏 MLA Prefiller（单池存 KV+Indexer）向 HiSparse Decoder（KV 驻主机共享池、Indexer 驻 GPU）的跨布局 Mooncake 导入，仅由 Decoder TP rank 0 代表申请主机池写入并按层/组 ID 配对【作者报告】；  
     - `#60843` 针对 GB10/DGX Spark 等集成统一内存 GPU 无法直接对设备内存调用 `ibv_reg_mr`/DMA-BUF 注册零拷贝 RDMA 的硬件限制，新增 `--kv-cache-host-pinned` 以透明大页锁页内存承载 KV 供 UCX/RDMA 线速（109 Gbit/s）传输，同时利用系统内存一致性在 GPU L2 中高速缓存读取。2×DGX Spark（Qwen3.8-27B NVFP4）实测 P→D 传输提速 **12–16×**（203 MB 由 2.1–2.6s 降至 0.18s；245K 8.3 GB 由 15.7s 降至 1.2s），TTFT 降低 **28%–46%**【作者报告】。

8. **[vllm#63674](https://github.com/vllm-project/vllm/pull/63674) / [vllm#65690](https://github.com/vllm-project/vllm/pull/65690) / [vllm#71056](https://github.com/vllm-project/vllm/pull/71056) & [vllm#68845](https://github.com/vllm-project/vllm/pull/68845) / [vllm#70775](https://github.com/vllm-project/vllm/pull/70775) `ROCm MoRI-IO 与 KV Offload/UMBP 合批`**  
   - **状态**：全部 `Merged` ｜ **合并时间**：`11-30 17:25` 至 `12-03 17:11`（UTC+8）  
   - **技术要点**：AMD 生态下，`#63674` 为多模态 EC CPU 连接器接入 `"ec_transport": "moriio"`；`#65690` 将 MoRI-IO READ 握手失败收敛至单请求报错而非拖垮整台 Decode 引擎；`#71056` 允许无 Mamba 的循环缓冲区（如 DeepSeek-V4.1）使用 MoRI-IO 默认 WRITE 模式。同时，KV Offload/UMBP 侧通过 `#68845` 合并相邻同层 KV 命中源区（4×16K hit 调度中位耗时从 22.81 ms 降至 **15.19 ms，-33.4%**【作者报告】）与 `#70775` UMBP 块外层单范围拷贝，显著降低调度器 Python 迭代成本。

#### 2.6.3 SGLang PD 分离传输抽象、异步就绪流水线与 TENT 拓扑优化

9. **[sglang#46614](https://github.com/sgl-project/sglang/pull/46614) & [sglang#53825](https://github.com/sgl-project/sglang/pull/53825) `PD 公共 Transport 抽象与 /route 协议版本协商`**  
   - **状态**：均已 `Merged` ｜ **合并时间**：`#46614` (`11-28 12:18`)、`#53825` (`12-03 13:30`)（UTC+8）  
   - **传输机制（控制/传输层）**：`#46614` 继 Mooncake 之后把 NIXL 引擎注册、内存导入/重载、预准备描述符列表全部抽离封装至 `NixlTransport` 通用接口；`#53825` 在 `/route` 握手阶段主动上报 `transfer_backend` 及控制面 ZMQ 线协议版本号列表（当前基线为 v0），彻底杜绝混部不同提交或跨后端版本时发生位置解析错位静默损坏。

10. **[sglang#45337](https://github.com/sgl-project/sglang/pull/45337) / [sglang#53880](https://github.com/sgl-project/sglang/pull/53880) / [sglang#54576](https://github.com/sgl-project/sglang/pull/54576) / [sglang#54845](https://github.com/sgl-project/sglang/pull/54845) & [sglang#54294](https://github.com/sgl-project/sglang/pull/54294) / [sglang#54814](https://github.com/sgl-project/sglang/pull/54814) / [sglang#54812](https://github.com/sgl-project/sglang/pull/54812) `prefill_complete 与 PD 低延迟流水线七连合`**  
    - **状态**：全部 `Merged` ｜ **合并时间**：`11-29 08:46` 至 `12-04 08:21`（UTC+8）  
    - **传输机制（控制/传输层）**：  
      - 打通 `--disaggregation-decode-allocation-policy prefill_complete`（Decode 在 Prefill 结束后再预留 KV 槽位）对 **PP Prefill**（`#45337`，GLM5.2 高吞吐下降低 Decode 约 70% 预留占位，且改由传输工作线程直接发送完成信号省去 1–2 个 PP forward 迭代的 TTFT【作者报告】）、**Decode DCP 扇入注册与全量 TP/CP `MIN` 房间释放一致性**（`#53880`、`#54576`，已通过 16P+16D 3,600s 压测）、以及 **NIXL 后端支持**（`#54845`）；  
      - `#54814` 与 `#54294` 将排队驻留请求（parked request）最后一段 KV 发送迁移到公共控制面事件的 `_on_transfer_info_ready` 异步回调触发，不再干等调度步末轮询。  
    - **数据面优化**：`#54812` 将 MLA Prefill DCP1→Decode DCP>1 时的 `relayout` 打包窗口切分下沉至 Mooncake/NIXL 传输工作线程自身持有缓冲区内执行，彻底摘除主调度线程对 Decode 元信息的阻塞等待，**实测平均 TTFT 降低 10.2%，中位 TTFT 降低 14%**【作者报告】。

11. **[sglang#52863](https://github.com/sgl-project/sglang/pull/52863) / [sglang#52858](https://github.com/sgl-project/sglang/pull/52858) / [sglang#47920](https://github.com/sgl-project/sglang/pull/47920) / [sglang#48842](https://github.com/sgl-project/sglang/pull/48842) / [sglang#48874](https://github.com/sgl-project/sglang/pull/48874) / [sglang#52946](https://github.com/sgl-project/sglang/pull/52946) `NIXL/Mooncake 异构切片对齐与 TENT 拓扑防拥塞`**  
    - **状态**：全部 `Merged` ｜ **合并时间**：`11-28 05:34` 至 `12-01 14:23`（UTC+8）  
    - **核心拆解**：  
      - **数据面与跨布局对齐**：`#52863`、`#52858` 在 NIXL 中复用 Mooncake 映射，打通 DSA 交错 CP 层切分与 page-sharded 索引传输；`#47920` 修复 Qwen CP+整专家 EP 并行，将分散 NIXL 头切片打包为有界每工作进程 GPU 缓冲做合批直写；`#48842` 启用 FA3 滑动窗口 Draft KV 环形池并通过 NIXL 同步 `DRAFT_RING` 与 `REQUEST_ROW`，4×H200 上将 Draft KV 占用压缩至 **~0.85 GiB**【作者报告】；`#48874` 修复昇腾 NPU 下 Mooncake P/D 非对称 PP 布局时按位置索引错配导致的输出乱码，改为按全局注册层 ID 对齐（**【独立验证】**：已获社区开发者在关联 issue `#49031` 的 GLM-5.3 NPU 部署中复测确认消除乱码）；  
      - **RDMA 网络传输层**：`#52946` 为 `SGLANG_MOONCAKE_TRANSFER_ENGINE=tent` **默认开启 `closest_tier_only: true`**，强制本地与远端 NIC 落在距目标 GPU 最近的同一 PCIe 交换层级，避免跨 CPU Root Complex 引发的链路反压，8×H20 4×400G CX7 RoCE 3:1 incast 压测下将 **PFC 暂停帧彻底清零**【作者报告】。

12. **[sglang#53553](https://github.com/sgl-project/sglang/pull/53553) / [sglang#51722](https://github.com/sgl-project/sglang/pull/51722) / [sglang#54916](https://github.com/sgl-project/sglang/pull/54916) `KV Sharding Rust 核心、零同步回收与 KVCR 直连统一缓存`**  
    - **状态**：`#53553` `Merged` (`11-28 11:52`)；`#51722`、`#54916` `Open`（`12-01`、`12-03` 更新）（UTC+8）  
    - **技术要点**：`#53553` 为 Rust radix-tree 核心补齐 `rotation_phase_of` 绑定，使 `--enable-kv-cache-sharding` 不再被迫回退 Python 树（Rust 核心 979 用例与 4×B300 P/D GSM8K 0.79 通过【作者报告】）；`#51722` 作为 4 部曲零主机同步第 1 步，在主机直接按闭合公式 `(rotation_base + P) % N` 计算归属分片类而省去 400 次 `cudaStreamSynchronize`，单靠本项即获 PP2 端到端吞吐 **+5.9%**【作者报告】；`#54916` 接续已解冻重开的 `#45650`，将 [KVCR](https://github.com/ai-dynamo/kvcr) 外部直连链接器（经 NIXL 跨节点 DRAM/GPU 分层搬运）重基并整合逐层加载优化后接入 SGLang 统一缓存。

---

### 2.7 sparse_disk（稀疏权重/Engram 落盘加载、KV 存储分层与权重快照）

1. **[vllm#61083](https://github.com/vllm-project/vllm/pull/61083) `[Core] Add sparse_disk weight transfer backend`**  
   - **状态**：`Closed`（未合入关闭） ｜ **作者**：`AravindKurapati` ｜ **时间**：创建 `10-11 22:23` / 关闭 `11-27 23:03`（UTC+8）  
   - **核验要点**：该 PR 复用与 `sparse_nccl` 完全相同的 `SparseWeightPatch` 接口，将补丁以带格式标记的 `safetensors` 文件写入共享存储实现无 GPU/无 NCCL 组训练端增量同步。关闭前虽已通过 19 项 CPU 单测（含防误加载完整 checkpoint 校验）【作者报告】，但最终于 `11-27 23:03` 在无 GPU 验证的情况下关闭归档。

2. **[vllm#66464](https://github.com/vllm-project/vllm/pull/66464) & [vllm#66941](https://github.com/vllm-project/vllm/pull/66941) `Qwen PLE 磁盘卸载 io_uring O_DIRECT 与异步 Chunk 预取`**  
   - **状态**：`#66464` `Open`（`12-04 03:23` 更新）；`#66941` `Draft`（`12-03 12:29` 更新）（UTC+8）  
   - **传输机制（控制/传输层）**：`#66464` 在 `fs_io_C` 中使用原始系统调用实现的批量 `O_DIRECT` `io_uring` 读取器（无 `liburing` 依赖，Docker seccomp 受限时自动回退 `O_DIRECT pread`，tmpfs/overlayfs 回退原缓冲路径），替代原先导致高达 **47.5 GiB** 系统页缓存膨胀的 `os.preadv`（降至 **0.00 GiB**）；`#66941` 则利用当前步既有的 stream sync 将下一 prefill chunk 所需行号传给主机预取，与 GPU 计算流水重叠。  
   - **数据面优化**：将零散按行读取合并为连续物理跨度 Span 读，并支持不精准预测时无损丢弃、仅采信 ID 匹配行。  
   - **测试与性能**：GB300 Qwen PLE 实测（均系【作者报告】）：`#66464` 较主干 buffered `disk_offload` 将 TTFT 压低 **1.65–2.15×**（32K×16: 8.85s -> 5.04s；128K×16: 33.5s -> 20.1s）、16 并发 Decode 提升 6%–53%；叠加 `#66941` 预取后，32K/128K 场景 TTFT 再降 **16%–22%**（128K×1: 4.12s -> 3.24s）。

3. **[vllm#70324](https://github.com/vllm-project/vllm/pull/70324) / [vllm#70306](https://github.com/vllm-project/vllm/issues/70306) / [vllm#64500](https://github.com/vllm-project/vllm/pull/64500) / [vllm#62238](https://github.com/vllm-project/vllm/pull/62238) / [vllm#71712](https://github.com/vllm-project/vllm/pull/71712) `DeepSeek-V4.1 与 HY4 Flash Engram 稀疏表落盘及加载防爆显存`**  
   - **状态**：`#71712` `Draft`（`12-04 09:35` 更新）；其余 4 项 `Open`  
   - **核心拆解**：  
     - **存储与加载传输**：`#71712` 揭示了一个严重加载期 OOM 缺陷——启用 `--load-format fastsafetensors` 加载 `DeepSeek-V4.1-Flash`（单个 Engram 分片即达 94.56 GiB）时，即使默认配置 `cpu_offload=True`，加载器仍会先把全部 `.safetensors` 文件送入 GPU HBM `FilesBufferOnDevice` 导致立即崩毁，现正修改为按正则识别并分流至主机内存；`#70306`/`#70324` 首次将 `--engram-config '{"disk_offload": true}'` 拓展至总计 **118.02 GiB**（BF16）的腾讯 `Hy4-flash-FP8` Engram 表，在 L40 通过 BF16/FP8 原生 `safetensors` 精确输出对齐测试（11 项通过【作者报告】）；`#62238` 面向 128 GB 内存受限节点（如 Strix Halo / DGX Spark APU）以按 rank `mmap` 懒加载 197 GB Engram 稀疏表；`#64500` 则为 CPU 卸载的 DSv4.1 Engram 增加 Numba 后台行预取线程与双缓冲拼盘。

4. **[sglang#51381](https://github.com/sgl-project/sglang/pull/51381) / [sglang#52402](https://github.com/sgl-project/sglang/pull/52402) / [sglang#52462](https://github.com/sgl-project/sglang/pull/52462) / [sglang#52465](https://github.com/sgl-project/sglang/pull/52465) / [sglang#51431](https://github.com/sgl-project/sglang/pull/51431) & [sglang#51045](https://github.com/sgl-project/sglang/issues/51045) `HiCache L3（KVCR/File/HF3FS）存储闭环与安全隐患`**  
   - **状态**：前 5 项均已 `Merged`（`12-01 06:55` ~ `12-04 02:57`）；`#51045` `Open`（Bug Issue）  
   - **传输机制（控制/传输层）**：`#51381` 将 KVCR 接入 HiCache L3 存储后端，首次消费请求级 `kv_hints` 从邻居节点私有 KVCR DRAM 池直读页面；`#52402` 补全控制面闭环，仅在全 TP×CP 分片实际驻留后向 Dynamo 发布 `ownership: "kvcr"` 事件避免路由假命中；`#52462` 将共享目录持久化能力（HiCache File L3）推广至 `--enable-kv-cache-sharding`；`#51431` 修复 HF3FS 部分命中 L3 时 `_batch_get` 返回下标错位 Bug；`#51045` 则紧急暴露：由于 HiCache File 密钥键名缺乏 `dtype` 与存储布局指纹，以不同 `--dtype`（如 fp16 写、bf16 读）重启服务时会静默命中错误字节并返回 **HTTP 200 全量乱码**。  
   - **数据面优化**：`#52465` 在 MHA 异步回写中合并连续主机槽位并在 64 MiB 限额下将单轮暂存提升至最高 4096 tokens，H200 上将 `page_size=1` 的 32K token 写回耗时由 267 ms（15.0 GB/s）优化至 **92 ms（43.3 GB/s，+2.89×）**【作者报告】。

5. **[sglang#51728](https://github.com/sgl-project/sglang/pull/51728) / [sglang#52024](https://github.com/sgl-project/sglang/pull/52024) / [sglang#54060](https://github.com/sgl-project/sglang/pull/54060) / [sglang#46470](https://github.com/sgl-project/sglang/pull/46470) & [sglang#53151](https://github.com/sgl-project/sglang/issues/53151) `weight_cache 快照协议化与 AOT 静态前缀产物`**  
   - **状态**：前 4 项 `Merged`（`11-28 06:10` ~ `12-04 00:36`）；`#53151` `Open`  
   - **传输机制（控制/传输层）**：`#46470` 为常驻权重缓存守护进程与升级后推理引擎握手加上强一致协议整数版本检查，拒绝不匹配时退回磁盘；`#52024` 与 `#54060` 分别修复 ModelOpt 量化加载路由旁路问题及将 `moe_runner_backend` 纳入缓存指纹校验；`#53151` 则围绕长 Agent 系统提示词（16k–64k tokens）展开探讨，拟脱离线上 GPU Prefill 计算，通过 CI/CD 离线构建带版本的“KV-Cartridges”制品按需加载并钉死在 `RadixCache` 防止 LRU 驱逐抖动。  
   - **数据面优化**：`#51728` 正式合入 `load_diff` 二进制格式规范（含张量视图、普通属性如 MLA `w_kc`/`w_vc`、后处理标量字典及存储 BLAKE3 摘要），为下一步让所有加载后重排/量化模型均实现零重算快照分享铺平道路。

---

## 三、 无实质代码或方案更新的旧 PR / Issue 单列清单

> 通过对创建时间在窗口之前、但本期 `updated_at` 进入窗口内的条目进行 Commit 时间线与 Timeline 事件逐一剥离核验，以下条目在本期内 **无任何实质性新代码提交（`inWinCommits = 0`）或实质设计/方案变动**，其刷新仅源于自动化机器人打标、rebase 冲突提醒、手动触发重跑 CI、`stale` 休眠预警/关闭，或仅被新 PR 跨条目引用：

| 仓库与编号 | 标题 | 当前状态 | 窗口内实际触发事件核验（UTC+8） | 所属技术域 |
| :--- | :--- | :---: | :--- | :---: |
| [vllm#64418](https://github.com/vllm-project/vllm/issues/64418) | `[RFC] Load plan for weight transfer` | Open | 窗口内仅被新 PR（`#68038`/`#71384`）引用为关联背景，自身无新评论或方案修改 | RDMA / 权重传输 |
| [vllm#60949](https://github.com/vllm-project/vllm/pull/60949) | `[RL] Support model-native rank-local destinations for NCCL M2N` | Open | 提交停留在 `10-23`，`11-30` 仅触发 `needs-rebase`/label 事件，`inWinCommits = 0` | NCCL M2N |
| [vllm#68065](https://github.com/vllm-project/vllm/pull/68065) | `[RL][Weight Transfer] Packed NCCL: planned producer and planned receive` | Draft | 自身最后更新停留在 `11-21`，`12-03` 仅被 `#71438` cross-reference 引用 | NCCL M2N |
| [sglang#39990](https://github.com/sgl-project/sglang/pull/39990) | `Add NCCL M2N receiver for Miles weight updates` | Open | 代码停留在 `10-02`，`12-04 02:54` 仅触发 `run-ci` 重跑，`inWinCommits = 0` | NCCL M2N |
| [sglang#53217](https://github.com/sgl-project/sglang/pull/53217) | `[Refactor] pd: Add the Transport control plane and move Mooncake onto it` | Draft | 仅见标签/关联变动，`11-30` 后无窗口内实质代码 commit（`inWinCommits = 0`） | RDMA / PD |
| [sglang#45650](https://github.com/sgl-project/sglang/pull/45650) | `[Feat] cache: Add KVCR direct-device linker` | Open | `inWinCommits = 0`；`12-03` 被 stale bot 自动关闭后由 maintainer 重开并标记 ready（已有继任重构 `#54916`） | RDMA / KVCR |
| [sglang#48976](https://github.com/sgl-project/sglang/pull/48976) | `[Feat] deepseek_v4: [sglang-miles] DSpark over DeepEP under attention` | Open | `12-04 02:54` 仅由 `@guapisolo` 批量重新请求 review，未见新 commit 推入 | 消息 IPC / EP |
| [sglang#48106](https://github.com/sgl-project/sglang/pull/48106) | `[Feat] KV Cache: elastic memory pool with VMM (kvcached)` | Closed | `12-02 09:26` 由 `github-actions[bot]` 因长期不活跃自动关闭 | CUDA IPC / VMM |
| [sglang#45647](https://github.com/sgl-project/sglang/pull/45647) | `[Feat] hicache: Add KVCR storage backend` | Closed | 原单 PR 已拆分为 `#51381`（已合并）+ `#52402`（已合并），本期于 `12-01` 关闭归档（仅余外部仓库引用提交） | sparse_disk / HiCache |
| [vllm#50887](https://github.com/vllm-project/vllm/pull/50887) | 旧 IPC/通信相关停滞 PR | Closed | `12-04 09:58` 由 `github-actions[bot]` 因长期不活跃自动关闭 | 综合 |
| [vllm#50941](https://github.com/vllm-project/vllm/pull/50941) / [vllm#54244](https://github.com/vllm-project/vllm/pull/54244) | 90 天无活动待关闭旧 PR | Open | 分别于 `12-04 09:58`、`12-02 09:56` 被自动化标记 `stale` 预警 | 综合 |
| [vllm#59113](https://github.com/vllm-project/vllm/pull/59113) / [vllm#58159](https://github.com/vllm-project/vllm/pull/58159) / [vllm#61109](https://github.com/vllm-project/vllm/pull/61109) / [vllm#59325](https://github.com/vllm-project/vllm/pull/59325) / [vllm#54421](https://github.com/vllm-project/vllm/pull/54421) | 冲突待变基旧 PR（含 `mergify` 冲突提醒） | Open | `11-27 ~ 12-03` 仅由 `mergify[bot]` 添加 `needs-rebase` 提示或他人跨 PR 引用，无作者新代码推送 | 综合 |
| [vllm#56337](https://github.com/vllm-project/vllm/pull/56337) / [vllm#61639](https://github.com/vllm-project/vllm/pull/61639) | 多模态/Qwen 相关遗留旧 PR | Open | 仅 `11-30 ~ 12-01` 触发自动打标（`qwen`）或跨 PR 引用，无实质修改 | 综合 |
| [vllm#59094](https://github.com/vllm-project/vllm/pull/59094) / [vllm#62123](https://github.com/vllm-project/vllm/issues/62123) | `/scale_elastic_ep` 权限与并发相关旧条 | Open | 本期仅包含礼貌性催审 ping 或方向说明性简短回复，未涉及代码更新 | Sparse NCCL |

> *特别辨析*：[vllm#68366](https://github.com/vllm-project/vllm/pull/68366)（+8 commits 且改向 B300 Joint MoE）、[vllm#68224](https://github.com/vllm-project/vllm/pull/68224)（+6 commits 重基推进）、[vllm#63335](https://github.com/vllm-project/vllm/pull/63335)（+3 commits）、[vllm#55228](https://github.com/vllm-project/vllm/pull/55228)（含新 rebase 与回归测试适配）、[vllm#61848](https://github.com/vllm-project/vllm/pull/61848)（合并主干且获审核打标 `ready`）、[sglang#44448](https://github.com/sgl-project/sglang/pull/44448)（+4 commits 及 force-push 重写 staging 逻辑）、[sglang#43676](https://github.com/sgl-project/sglang/pull/43676)（主干融合及根据 review 修订 `full_nvlink is False`）及 [sglang#35312](https://github.com/sgl-project/sglang/pull/35312)（`12-04 02:54` 实际 force-push 更新分支），均经时间线核验存在真实代码或设计迭代，已严格计入第二章主报告中，未误判为停滞旧 PR。

---

## 四、 社区路线对比、核心风险预警与下周跟踪重点

### 4.1 vLLM vs SGLang 技术路线对比

| 维度 | vLLM (`vllm-project/vllm`) 本期策略 | SGLang (`sgl-project/sglang`) 本期策略 | 异同与架构启示 |
| :--- | :--- | :--- | :--- |
| **1. 权重同步与 RL 容错架构** | 强力收敛至 **Load Plan 单一事实源**：Sharded RDT（`#68038`）与 NCCL M2N（`#71384`）本周连续抛弃各自私有地址推断逻辑接入共享 Load Plan；并自顶向下通过 `#69590` 构建 4 步 RL 容错体系及 `#57968` 按 `cache_salt` 写入 Mooncake 共享专家对象。 | 围绕常驻本地服务的 **`weight_cache` 守护进程 + `load_diff` 模型快照格式** 推进：合入 `#51728`/`#46470`/`#52024`/`#54060`/`#52076`，主攻单机极速热启与显存压缩（销毁闲置 NCCL 省 630 MiB/卡），多机 M2N 仍滞留待推（`#39990`）。 | vLLM 更偏向大规模分布式/RL 异构网格直连与可恢复状态机；SGLang 在本地多实例复用和后处理状态无损快照化方面颗粒度更细。 |
| **2. 无 P2P PCIe / 消费级通信** | 多路线齐头并进：`#69979` 攻克 TP2 小包 `PinnedHostAllReduce`（已获第三方验证），`#70872` 探索 8×L4 大包 `HostStagedAllReduce`，`#70861`/`#70871` 给出 `Ring+LL,Simple` 调优基线；同时以 `#71638` 推动 P2P 机器自动启用 PCIe IPC。 | 同作者同步落子 `#54159` 两卡 `PinnedHost` 路径外，另开辟 `#53590` 双 PCIe Switch 四卡分级 `pcie_pair` 内核；同时在数据中心高端卡上通过实测及时止损，撤销 SM90 过时的 AR Fusion 默认开启（`#51146`）。 | 两社区对非 NVLink 拓扑的重视度本周达到新高，通过自研 pinned-host 与分层 P2P 绕开 NCCL SHM 多跳是高度一致的共识。 |
| **3. PD 分离传输协议与控制面** | 聚焦**工程减负与长尾异构打通**：在 NIXL/Mooncake EC/PD 上大幅裁剪调度线程负担（`#71317` 235MB->19B ACK、`#71498` Nx3 数组）、收敛 Mamba backoff 默认开启负优化（`#71368`/`#71513`），并加速非 NV 通道落地（XPU `ze_ipc` `#60025`、ROCm MoRI-IO）。 | **全栈重构控制面与异步状态流**：抽离统一 `Transport` 接口（`#46614`）与 `/route` 版本协商（`#53825`）；高密合入 7 项 PR 打通 `prefill_complete` 与事件驱动发送（`#54812` TTFT -14%）；在底层传输开启 TENT `closest_tier_only` 清零 PFC 暂停帧（`#52946`）。 | SGLang 对 PD 协议栈的解耦、延迟分配和网络微调更激进深入；vLLM 则擅长及时收拢生产瓶颈（如 EC 调度阻塞与 Mamba 错位退化）。 |
| **4. 异构硬件通信支持** | 合入 ROCm AITER 动态 EPLB（`#70258`）、MoRI-IO 多模态及混合缓存扩展（`#63674`/`#71056`）、XPU UCX `ze_ipc` 与 SparseHCCL hook 解耦（`#70341`）；RDNA4 PCIe Custom AR 临近落地（`#61848`）。 | 全面发力 AMD gfx1250（`carv2` 设为默认、`#50910` 设备 IPC 取代 RCCL、全宽 DCP 复用 TP 省 12.7% KV 显存、`#53117` Ulysses 头组重叠）；合入昇腾 NPU LPLB（`#50975`）、UVA 卸载（`#41530`）及寒武纪 MLU Tensor IPC（`#48653`）。 | 双方对 AMD（MI355X/MI455X）、昇腾 NPU 与 XPU/MLU 的定制通信栈已从“能跑”跃迁至“全栈显存与拓扑抠优”。 |
| **5. 稀疏卸载与 KV 分层存储** | 专注 **超大规模稀疏嵌入（Engram/PLE）落盘读加速**：推进 `io_uring` `O_DIRECT`（`#66464` 消除 47.5 GiB 页缓存膨胀）与预测预取（`#66941`），并将 `disk_offload` 覆盖至 118 GiB HY4 Flash（`#70324`）及修复 `fastsafetensors` 爆 HBM（`#71712`）。 | 专注 **分布式统一缓存分层与系统工程**：合入 KVCR HiCache L3 + Dynamo 驻留事件发布（`#51381`/`#52402`）、Rust 分片树（`#53553`）、连续写回提速 2.89×（`#52465`），同步探索 `KV-Cartridges` AOT 离线前缀（`#53151`）。 | vLLM 在大表稀疏参数 `O_DIRECT`/异步磁盘 I/O 上工程更扎实；SGLang 则在 KV L3 多节点协同路由与无锁 Rust 核心上领先一步。 |

---

### 4.2 核心技术与工程风险提示

1. **【P0 高危】B200 TP8 NVSwitch 异常触发 `trtllm` 回退生成全量乱码**（[vllm#71690](https://github.com/vllm-project/vllm/issues/71690)）  
   - **风险描述**：当 SM100 设备 NVSwitch Fabric 状态异常导致 `cuMulticastBindMem` 报错 `CUDA_ERROR_ILLEGAL_STATE` 时，vLLM 自动静默回退至 `backend=trtllm` 并继续输出全量损坏文本/感叹号，极难通过网关健康检查发现。  
   - **建议措施**：生产集群在问题定位修复前避免自动降级回退，或监控 Fabric `401` 错误并立即隔离重启异常节点。

2. **【P0 高危】Rust 前端无界 ZMQ 等待导致实例“假活”但 `/health` 持续返回 200 OK**（[vllm#70054](https://github.com/vllm-project/vllm/issues/70054)）  
   - **风险描述**：启用 `VLLM_USE_RUST_FRONTEND=1` 时，若 Python `EngineCoreProc` 卡死，ZMQ 发送协程无限阻塞且不摘除健康标志，会导致 K8s Ingress/LB 持续向故障节点打入流量造成大面积请求超时。

3. **【P0 高危】HiCache File 跨 `--dtype` / 布局重启静默复用产出乱码**（[sglang#51045](https://github.com/sgl-project/sglang/issues/51045)）  
   - **风险描述**：因当前 File L3 缓存键未将 `dtype` 与物理张量排布编码进缓存键，同一目录切换 fp16/bf16（两者字节尺寸相同）会命中旧脏数据并返回 HTTP 200 乱码。  
   - **建议措施**：变更模型精度或分布式切分配置时，务必清空或隔离 `--hicache-storage-backend file` 持久化目录。

4. **【P1】EPLB 与独立通信组导致的隐性显存吞噬与 `fastsafetensors` 爆 HBM 风险**（[vllm#71076](https://github.com/vllm-project/vllm/pull/71076)、[vllm#71712](https://github.com/vllm-project/vllm/pull/71712)）  
   - **风险描述**：旧版 `vllm` 启用 EPLB + CPU Gloo 后端时会在 `profile_run` 悄悄吃掉 ~5.17 GiB 显存；而对带百 GB 级 Engram 表的模型（如 DeepSeek-V4.1-Flash）开启 `fastsafetensors` 加载器会在 CPU offload 生效前直接撑爆 GPU HBM。建议及时升级包含 `#71076` 的主干版本，并回避未修补前在百 GB Engram 模型上使用 `fastsafetensors`。

5. **【P1】集群长 `TMPDIR` 引发 Blackwell MNNVL `AF_UNIX` 路径截断静默失能**（[sglang#54330](https://github.com/sgl-project/sglang/pull/54330)）  
   - **风险描述**：容器调度平台（如 Slurm/K8s）注入超过 ~60 字符的 `TMPDIR` 环境变量时，FlashInfer `SymmDeviceMemory` 套接字创建突破 Linux 107 字节上限后静默退化，使整台 B200/B300 服务器失去 MNNVL 融合加速。在 `#54330` 合入前，部署时建议显式指定短路径 `TMPDIR=/tmp`。

6. **【P2】非阻塞 NCCL (`NCCL_COMM_BLOCKING=0`) 与 `torch.compile` + EP 兼容性断裂**（[vllm#71429](https://github.com/vllm-project/vllm/issues/71429)、[sglang#54048](https://github.com/sgl-project/sglang/issues/54048)）  
   - **风险描述**：vLLM 在 `NCCL_COMM_BLOCKING=0` 下调用分组 `all_to_all_single`（含 batch-sharded sampling）即刻崩溃；SGLang 打开 `--enable-torch-compile` 叠加 DP Attention + EP 会在 PyNccl 处遭遇 `torch.Stream` 缺少 `.cuda_stream` 属性崩溃（修补 `#54107` 在审中）。

---

### 4.3 下周重点跟踪清单

| 优先级 | 项目与编号 | 跟踪方向 | 下周关注要点 |
| :---: | :--- | :--- | :--- |
| **P0** | [vllm#69979](https://github.com/vllm-project/vllm/pull/69979) & [sglang#54159](https://github.com/sgl-project/sglang/pull/54159) | **消费卡无 P2P `PinnedHostAllReduce`** | 跟踪 `vllm#69979` 获独立验证后的合入进展，以及 `sglang#54159` / 8×L4 `vllm#70872` 在多卡场景下的 CI 与维护者审校反馈 |
| **P0** | [vllm#71690](https://github.com/vllm-project/vllm/issues/71690) & [vllm#70054](https://github.com/vllm-project/vllm/issues/70054) | **生产静默故障止血修复** | 关注 B200 MNNVL 回退 `trtllm` 乱码根因定位（FlashInfer/vLLM 修复补丁）与 `vllm-rs` ZMQ 发送超时健康状态熔断修复 |
| **P0** | [sglang#52236](https://github.com/sgl-project/sglang/pull/52236) | **SM100 DeepEP 64-SM 调优** | 范围已按 `@BBuf` 建议收窄至 B200 `(10,0)`，跟踪 B200 CI 复跑通过状态及最终合入 |
| **P0** | [vllm#68366](https://github.com/vllm-project/vllm/pull/68366) | **B300 `NVLinkOneSided` MegaMoE** | 本期刚定型切换至 FlashInfer Joint MoE，跟踪下周 8×B300 EP8 验证数据出炉与代码更新 |
| **P1** | [sglang#54330](https://github.com/sgl-project/sglang/pull/54330) & [sglang#54107](https://github.com/sgl-project/sglang/pull/54107) | **MNNVL `AF_UNIX` 硬化 & `torch.compile` 修复** | 跟踪 Blackwell `TMPDIR` 截断修复与 `PyNcclCommunicator` `.native_handle` 适配的审校合入 |
| **P1** | [vllm#66464](https://github.com/vllm-project/vllm/pull/66464) & [vllm#66941](https://github.com/vllm-project/vllm/pull/66941) | **PLE 磁盘卸载 `io_uring` 与异步预取** | 跟踪 `#66464` 是否完成审校合入主干，进一步观察与 `#71712`（`fastsafetensors` CPU 分流）的协同落地 |
| **P1** | [vllm#68138](https://github.com/vllm-project/vllm/pull/68138) & [vllm#71638](https://github.com/vllm-project/vllm/issues/71638) | **PCIe IPC KV 预留与自动启用策略** | 关注 `#68138` 最新 `ad39a31` 是否获得第三方实机复测，以及 `#71638` 自动探测全对全 P2P 的方案定型 |
| **P1** | [sglang#51722](https://github.com/sgl-project/sglang/pull/51722) & [sglang#54916](https://github.com/sgl-project/sglang/pull/54916) | **KV-Shard 零同步与 KVCR 直连统一缓存** | 跟踪“零主机同步”4 部曲合入节奏及 `#54916` 对比 Mooncake linker 的公开基准评测结果 |
| **P2** | [vllm#63335](https://github.com/vllm-project/vllm/pull/63335) & [vllm#68224](https://github.com/vllm-project/vllm/pull/68224) | **有界 CUDA IPC 特征传输 & DeepEP-DeepGEMM 直消** | 跟踪 `#63335` 独立投机解码 IPC 系列收官，以及 `#68224` 上 H100/B200 GPU 端实测补全 |
| **P2** | [sglang#51045](https://github.com/sgl-project/sglang/issues/51045) & [sglang#51729](https://github.com/sgl-project/sglang/pull/51729) | **HiCache 键指纹安全 & `weight_cache` 全栈快照** | 关注 HiCache File L3 的 `dtype`/layout 键隔离补丁，以及 `load_diff` 栈（`#51729`/`#51730`/`#52430`）随 `#51486` 合入后的推进 |
