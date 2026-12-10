# A2 NDR AscendStore 软件实现设计

适用版本为 `YuanHua010808/vllm-ascend` 的 `a2-ndr-adaptation` 分支，代码快照为 `dcf43ea`，上游基线为 `50e0ce6`。面向负责 AscendStore、KV 缓存传输和 A2 部署的开发及评审人员。[实现快照](https://github.com/YuanHua010808/vllm-ascend/tree/dcf43ea06207640798a4d5b4fd0ea10a9e2a577b) · [相对基线的变更](https://github.com/YuanHua010808/vllm-ascend/compare/50e0ce60849a7b6fe6f94e1de085b6fc06e7006d...dcf43ea06207640798a4d5b4fd0ea10a9e2a577b)

## 1. 目标与适用范围

当一个 KV 缓存组在同一张量并行（TP）组的所有 rank 上持有字节相同的内容时，每个 rank 各自从远端 KV 池读取会重复搬运数据。本分支让配置的 root rank 读取该缓存组，再把数据分发到其余 rank 的本地 NPU 高带宽内存（HBM）。若一个 TP 组有 `T` 个 rank，相同数据按每个 key 从 `T` 次远端读取降为一次，再完成组内分发。端到端时延仍取决于 KV 池、组内链路和分批开销。

- TP 分发默认关闭。启用条件为 `tp_size > 1`、`dcp_size == 1`、`load_async=true`、`use_layerwise=false`，并显式选择拥有相同 KV 字节内容的缓存组。普通 TP 分片组继续各 rank 独立读取。
- 组内分发支持 `direct`、`packed` 和 `adxl_read`。ADXL 模式要求同一主机上的 TP 组和可加载的 ADXL/HIXL 桥接库。HCCL 模式依赖当前 TP rank 之间可用的 HCCL 通信。
- Mooncake 的 `rdma` 是 KV 池传输协议，`adxl_read` 是 root 到 peer 的 TP 分发模式。两者配置独立，可以用于同一条加载路径的不同阶段。

## 2. 组件与数据流

```mermaid
flowchart LR
    S["KVPoolScheduler<br/>查找前缀并构造 LoadSpec"]
    W["AscendStoreConnector / KVPoolWorker<br/>注册 HBM 并提交接收任务"]
    G["TP 控制组<br/>请求一致性与完成状态"]
    P["远端 KV 池<br/>Mooncake 可选 ascend 或 rdma"]
    R["Root rank 的 KV HBM"]
    E["Peer rank 的 KV HBM"]
    I["普通分片组<br/>各 rank 的 KV HBM"]
    S --> W
    W --> G
    W -->|"普通组各 rank 发起 GET"| P
    G -->|"复制组通过校验后由 root 发起 GET"| P
    P -->|"普通组数据"| I
    P -->|"复制组数据"| R
    R -->|"HCCL 广播或 peer ADXL READ"| E
```

| 组件 | 职责 |
| --- | --- |
| `AscendStoreConnector`、`KVPoolScheduler` | 生成加载与保存元数据，处理异步发送完成通知。 |
| `KVPoolWorker`、`KVCacheStoreRecvingThread` | 注册 KV 缓冲区，启动接收线程，按组生成 key 和地址，处理加载结果。 |
| `TpKvBroadcaster` | 逐 TP 组协商配置、管理独立 Gloo 控制组、校验请求、执行 HCCL 或调度 ADXL。 |
| `tp_kv_adxl.py`、`csrc/kv_adxl` | 管理 ADXL 会话、注册本地 HBM、读取 root 地址列表并通过 C ABI 发起 READ。 |
| `tp_adxl_pipeline.py`、`tp_adxl_stream.py` | 计算不会切开重叠源地址的分批边界，管理就绪状态、读取确认与窗口回收。 |
| `MooncakeBackend`、`GlobalTE` | 传递 KV 池协议和设备参数，管理进程内共享 TransferEngine。 |

## 3. 初始化与请求处理

### 3.1 KV 注册和 TP 初始化

`KVPoolWorker.register_kv_caches` 根据各缓存张量计算 HBM 区间，合并同一底层存储的视图，调用后端注册，再启动传输线程。worker 通过现有 TP CPU 组比较各 rank 的广播开关、组选项及配置。包括某个 rank 未启用在内的配置分歧在此阶段上报。[Worker 注册与启动](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L710-L815) · [配置协商](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_kv_broadcast.py#L143-L175)

启用时，`TpKvBroadcaster` 在接收线程启动前为当前 TP 组建立独立的 Gloo 控制组。各数据并行（DP）副本按自己的 TP 成员建组。各 rank 协商本地初始化结果。`direct` 和 `packed` 初始化 HCCL，`packed` 还会分配 staging 缓冲区并验证一次 NPU 字节拷贝。`adxl_read` 在原生层注册各 rank 的 HBM，交换 endpoint 和主机启动标识，随后由 peer 连接 root。启用有界窗口时，root 还会在回环地址启动私有 TCPStore。[广播初始化](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_kv_broadcast.py#L213-L319) · [ADXL 初始化](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_kv_adxl.py#L123-L195)

### 3.2 加载请求

1. Scheduler 根据本地及外部前缀命中构造 `LoadSpec`，worker 将可异步加载的请求入队。接收线程生成按缓存组组织的 key、本地地址、长度和 block ID。
2. 普通组由各 rank 独立发起 GET。对于启用 TP 分发的请求，各 rank 在控制组比较请求序号、请求 ID、root、按序 key、每个 key 的长度列表和 block ID。通过校验后才发起复制组的 root GET。参与 rank 即使没有分发条目，也会进入请求协商，避免其他 rank 等待。
3. 单批模式由 root 广播每 key 的 GET 结果。只要复制组内有失败的 key，就跳过该批数据分发。流水线模式按批发布 GET 状态，peer 只读已就绪的批次。
4. HCCL 以本地 NPU stream 同步作为完成边界。ADXL 以 peer 同步 READ 返回、控制组完成确认作为边界。请求接收成功后才向 worker 记录完成。单组 GET 失败走无效 block 上报路径。

[请求收集与执行](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py#L965-L1217) · [请求一致性与 GET 结果](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_kv_broadcast.py#L358-L421)

## 4. TP 分发实现

### 4.1 HCCL 直接广播与打包广播

| 模式 | 数据路径 | 完成边界 |
| --- | --- | --- |
| `direct` | 逐描述符把 KV 地址区间切成不超过 `SHARD_BYTES` 的片段。root 与 peer 分别以各自的 KV HBM 地址提交同序 HCCL 广播。 | 专用 NPU stream 同步，KV 数据对当前 rank 可用。 |
| `packed` | root 把离散 KV 区间复制到连续 staging，按片广播 staging。peer 再按本地地址 scatter。每个 rank 预分配一个 `PACK_BYTES` 大小的 staging。 | pack、广播和 scatter 在同一专用 stream 按序提交。整次传输完成后再释放描述符表。 |

`packed` 以逻辑 KV 字节顺序切分 staging 批次。单个拷贝描述符最多 65,536 字节，同一批内可合并相邻地址。各 rank 的本地地址、描述符数量和 scatter 分组允许不同，但逻辑字节顺序以及每批广播长度必须一致。重叠目标地址按原始写入顺序分波执行。同一波内的目标区间互不重叠。[打包规划](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_kv_broadcast.py#L34-L110) · [HCCL 数据提交](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_kv_broadcast.py#L423-L500)

### 4.2 ADXL READ

ADXL 初始化会注册 root 和 peer 的 KV 区间。每次请求协商通过后，各 rank 验证本地地址与长度落在注册区间内。root 通过控制组发布源地址列表，peer 根据本地目标地址生成不重叠的写入波次。缓存数据沿原生 READ 路径直接从 root HBM 写入 peer HBM。[ADXL 描述符与完成确认](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_kv_adxl.py#L197-L251)

| 运行方式 | 批次与同步 |
| --- | --- |
| 单批 READ | root 完成整批 GET 后发布结果。peer 完成 READ 后，各 rank 汇总状态。 |
| 两段流水线 | `PIPE2=1` 且 `STREAM` 为空。分割点按 `FIRST_PCT` 寻找最接近目标字节比例的安全边界。root 可以在 peer READ 当前批次时 GET 下一批。没有安全边界时用一个批次。 |
| 有界窗口 | `PIPE2=1` 且 `STREAM` 提供配置。按 `weights` 分配各批的目标字节比例，或按 `chunk_bytes` 尝试限制每批 GET 字节数。`depth` 限制可领先于 peer 确认的批数。不可拆分的跨度超过 `chunk_bytes` 时单独成批。 |

分批保持完整 key。规划器按 root 的源地址区间计算重叠连通分量，不在同一个分量中间切分。root 和 peer 用同一份 root 地址布局得到相同的 key 批次，防止下一批 GET 覆盖 peer 正在读取的源范围。peer 的目标波次仍按各 rank 自己的地址布局生成。[批次边界与两段流水线](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_adxl_pipeline.py)

```mermaid
sequenceDiagram
    participant R as Root rank
    participant T as TCPStore
    participant P as Peer rank
    R->>R: GET 批次 i 到本地 HBM
    R->>T: 发布批次 i 的 READY 或 FAILED
    P->>T: 等待批次 i 的状态
    P->>R: READY 后同步 READ 到本地 HBM
    P->>T: 按窗口需要发布 ACK 或失败确认
    R->>T: 窗口满时等待最早批次所有 peer 确认
    Note over R,P: 所有 rank 汇总完成状态后，root 清理本次请求的键
```

窗口使用请求序号、批次索引和 peer rank 区分状态键。只有影响后续 GET 的批次需要单独 ACK，其余尾批由最终 Gloo 汇总确认。peer READ 失败后停止后续 READ，仍按协议处理状态并发送需要的失败确认。root 清理状态键前先读取尚未消费的 ACK，防止 TCPStore 的迟到写入重新创建键。[TCPStore 与窗口协议](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_adxl_stream.py#L66-L194)

### 4.3 原生桥接

`csrc/kv_adxl/build.sh` 使用 `ASCEND_HOME_PATH` 指定的 CANN SDK，尝试匹配 ADXL 或 HIXL 的头文件、链接库与 C++ ABI，生成 `csrc/kv_adxl/libtp_adxl.so`。Python 通过 `ctypes` 加载，使用 `kv_open`、`kv_connect`、`kv_read`、`kv_close` 管理会话，使用 `kv_error` 读取原生错误。分支自带桥接库的 ABI 版本为 1，加载器也支持缺省版本符号的旧有五符号桥接库。桥接会记录初始化时的 ACL context，并在后台线程调用原生接口时切换到该 context。[构建脚本](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/csrc/kv_adxl/build.sh) · [C ABI](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/csrc/kv_adxl/kv_adxl.h) · [桥接实现](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/csrc/kv_adxl/bridge.cpp)

## 5. Mooncake 协议与 KV 保存

MooncakeBackend 从 `mooncake.json` 读取 `protocol`、`device_name` 和 `metadata_server`，在非 FabricMem 路径把这些参数传给 `GlobalTE`，并把底层引擎交给 store 使用。当前接受 `ascend` 和 `rdma`，`rdma` 要求 `ASCEND_ENABLE_USE_FABRIC_MEM=0`。`GlobalTE` 仅在初始化成功后发布引擎，以 `(hostname, device_name, protocol, metadata_server)` 判断能否复用。每个进程只有一个该全局实例管理的引擎，参数冲突会报错。[MooncakeBackend](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py#L63-L179) · [GlobalTE](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py)

异步仅接收步骤跳过保存。普通非 layerwise、无 TP mismatch 的同步路径中，部分命中后若该步产出了可保存的后缀，metadata 仍可以生成保存任务。发送线程按组跳过已在池中的区间，并在 PUT 前等待当前 forward 的 NPU event。发送完成通过 `finished_sending` 回传，scheduler 据此清理 `_delayed_free_req_ids` 中的对应条目。[保存元数据](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py#L1033-L1073) · [发送端](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py#L713-L886) · [发送完成回传](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L167-L179)

## 6. 异常处理与已知限制

| 异常 | 当前行为 |
| --- | --- |
| TP 配置不一致、控制组创建失败 | 启动失败。控制组创建失败时还无法协商降级。 |
| 所有 rank 可以汇总的模式初始化失败 | `STRICT=1` 时启动失败。`STRICT=0` 时可以协商回退到各 rank 独立 GET。ADXL 初始化失败的回退还要求 Python 层确认各 rank 回滚。 |
| 请求顺序、key、形状或描述符不一致 | 汇总后的 `TPRequestError` 使接收线程停止，错误经 worker 轮询上报。 |
| 单 KV 组发生 GET 失败 | 上报无效 block ID。复制组发生失败时跳过分发，并标记本次复制组加载的相关 block。 |
| 多 KV 组的 GET 失败 | 当前用 `KVReceiveError` 上报，避免把多组错误交给只支持扁平 block ID 的回退通道。 |
| 数据传输阶段的控制通信、HCCL 或 ADXL 异常 | 进入现有致命路径时退出 worker，退出码为 `86`。ADXL 流水线先按协议汇总 READ 结果，在状态未知的缓冲区上跳过重放。 |

当前快照还有四项已用 CPU 模拟复现的限制。对应修复可在合入前用相同场景回归。

| 限制 | 复现条件与处理方向 |
| --- | --- |
| `PP > 1` 的同协议混用启动失败 | 非 FabricMem 场景下，`MooncakeConnectorV1` 传当前 NPU 编号，AscendStore 默认传空设备名，即使协议同为 `ascend` 也会发生 `GlobalTE` 参数冲突。优先对齐两个调用方的有效设备配置。若要同进程混用 `ascend` 和 `rdma`，还需按引擎区分注册与资源生命周期。 |
| Layerwise 部分命中漏存新 KV | 同步命中一个块并计算一个新块时，`can_save` 会被置为 `False`。需把仅接收步骤的禁存条件收窄，并验证 layerwise 能继续存后缀。 |
| 广播组缺少启动时布局校验 | `GROUPS=all` 会接受分片组。含 rank 标识的分片 key 在首个命中请求才触发协商失败。需对显式组和 `all` 校验可复制布局。 |
| ADXL 桥接可能掩盖关闭失败 | 目前桥接析构不传递 `Disconnect`、`DeregisterMem` 或 `Finalize` 的失败返回值。Python 可能把原生回滚失败当成成功。需聚合原生清理状态并通过 ABI 返回。 |

[失败路径](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py#L1113-L1217) · [P/D 引擎调用](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L1984-L1989) · [Layerwise 保存开关](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L695-L715) · [原生清理](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/csrc/kv_adxl/bridge.cpp#L33-L44)

## 7. 部署配置

使用 `AscendStoreConnector`，在 `kv_connector_extra_config` 中设置 `backend=mooncake`、`load_async=true` 和 `use_layerwise=false`。通过 `MOONCAKE_CONFIG_PATH` 指向部署的 Mooncake 配置。只有经过布局确认的 KV 组才应列入 `VLLM_ASCEND_KV_TP_BROADCAST_GROUPS`。

以下变量名使用完整前缀，便于从部署配置对照。

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `VLLM_ASCEND_KV_TP_BROADCAST_GROUPS` | 空 | 空值关闭。逗号分隔组 ID，如 `0,2`。`all` 会选所有组，需要部署方确认每组布局。 |
| `VLLM_ASCEND_KV_TP_BROADCAST_MODE` | `packed` | `packed`、`direct` 或 `adxl_read`。 |
| `VLLM_ASCEND_KV_TP_BROADCAST_ROOT_RANK` | `0` | TP 组内 root 序号，范围为 `0` 到 `tp_size - 1`。 |
| `VLLM_ASCEND_KV_TP_BROADCAST_SHARD_BYTES` | `8388608` | 单次 HCCL 广播的最大字节数。 |
| `VLLM_ASCEND_KV_TP_BROADCAST_PACK_BYTES` | `33554432` | `packed` 模式每 rank 的 staging 字节数。 |
| `VLLM_ASCEND_KV_TP_BROADCAST_STRICT` | `1` | `0` 允许已协商的启动降级。 |
| `VLLM_ASCEND_KV_TP_BROADCAST_CONTROL_TIMEOUT` | `120` | Gloo 控制组与 TCPStore 超时，单位为秒。 |
| `VLLM_ASCEND_KV_ADXL_LIB` | 空 | ADXL 桥接动态库路径。 |
| `VLLM_ASCEND_KV_ADXL_IP` | 空 | ADXL endpoint IP。为空时依次使用 `VLLM_HOST_IP` 和 `127.0.0.1`。 |
| `VLLM_ASCEND_KV_ADXL_PIPE2` | `0` | `1` 启用 ADXL 分批流水线。 |
| `VLLM_ASCEND_KV_ADXL_FIRST_PCT` | `50` | 两段模式第一批的目标字节百分比，范围为 `0` 到 `100`。 |
| `VLLM_ASCEND_KV_ADXL_STREAM` | 空 | 窗口 JSON。`depth` 为正整数，`weights` 和 `chunk_bytes` 二选一。 |
| `VLLM_ASCEND_KV_ADXL_TIMEOUT_MS` | `30000` | 原生连接与 READ 的超时，单位为毫秒，有效范围为 `1` 到 `2147483647`。 |

窗口示例为 `{"depth":2,"chunk_bytes":8388608}`。权重窗口可以使用 `{"depth":2,"weights":[1,2,3]}`。启用窗口时需保证同一 TP 组各 peer 可连接 root 的回环 TCPStore。[环境变量定义](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/envs.py#L108-L144) · [窗口配置解析](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/tp_adxl_stream.py#L108-L133)

## 8. 验证与验收

在 `dcf43ea` 上运行了两套可直接执行的 CPU 测试，合计 **32 项通过**。用例使用硬件替身验证打包边界、重叠区间、配置和请求一致性、ADXL 批次选择、失败确认顺序、GET 与 READ 失败排空、发送时序以及 Python 对原生 ABI 的调用。

```bash
python3 tests/ut/distributed/ascend_store/test_ndr_regressions.py
python3 tests/ut/distributed/ascend_store/test_tp_transfer_control.py
```

`test_ndr_regressions.py` 通过 22 项，其中当前补丁新增 7 项。`test_tp_transfer_control.py` 通过 10 项。AscendStore 全量单测在本地 vLLM 依赖加载时中止，仓库格式检查因本地缺少 `pre-commit` 未启动。[NDR 回归测试](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/tests/ut/distributed/ascend_store/test_ndr_regressions.py) · [传输控制测试](https://github.com/YuanHua010808/vllm-ascend/blob/dcf43ea/tests/ut/distributed/ascend_store/test_tp_transfer_control.py)

| A2 实机验收项 | 通过条件 |
| --- | --- |
| 字节与推理正确性 | 对比关闭 TP 分发、`direct`、`packed` 和各 ADXL 模式。各 rank 的目标 KV 字节与对应的独立 GET 基线一致，推理输出符合相同配置的基线。覆盖非零 root、多个 DP 副本和复制组与分片组混合的请求。 |
| 错误与资源回收 | 注入后端 GET 失败、peer READ 失败或超时，验证不会消费未完成的 KV。验证启动回退、取消、连续请求和退出时的 HBM、原生会话及 TCPStore 状态。 |
| Mooncake RDMA | 用部署回归验证 A2 上实际 wheel、CANN 和网卡组合，覆盖引擎启动、HBM 注册、PUT、GET 及错误返回。 |
| 性能 | 在相同 TP、命中长度和并发设定下，对比各 rank 独立 GET 与 root GET 加分发。记录每请求远端 GET 字节量、加载时延、首 token 时延和每 rank staging 额外 HBM。 |
