#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
from collections.abc import Callable
from typing import Any

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition

env_variables: dict[str, Callable[[], Any]] = {
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to enable FlashComm optimization when tensor parallel is enabled.
    # This feature will get better performance when concurrency is large.
    # DEPRECATED: use additional_config.enable_flashcomm1 instead.
    "VLLM_ASCEND_ENABLE_FLASHCOMM1": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0"))),
    # Whether to enable msMonitor tool to monitor the performance of vllm-ascend.
    "MSMONITOR_USE_DAEMON": lambda: bool(int(os.getenv("MSMONITOR_USE_DAEMON", "0"))),
    # Whether to enable MLAPO optimization for DeepSeek W8A8 series models.
    # This option is enabled by default. MLAPO can improve performance, but
    # it will consume more NPU memory. If reducing NPU memory usage is a higher priority
    # for your DeepSeek W8A8 scene, then disable it.
    "VLLM_ASCEND_ENABLE_MLAPO": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_MLAPO", "1"))),
    # Whether to enable weight cast format to FRACTAL_NZ.
    # 0: close nz;
    # 1: only quant case enable nz;
    # 2: enable nz as long as possible.
    "VLLM_ASCEND_ENABLE_NZ": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_NZ", 1)),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Whether to enable fused MC2 (`dispatch_ffn_combine/mega_moe`).
    # 0, or not set: default ALLTOALL and MC2 will be used.
    # 1: ALLTOALL and MC2 might be replaced by `dispatch_ffn_combine/mega_moe` operator.
    # `dispatch_ffn_combine` can be used only for moe layer with W8A8, EP<=32, non-mtp, non-dynamic-eplb.
    # `mega_moe` can be used only for moe layer with W8A8/W4A8/bf16(none quant), EP<=64, non-dynamic-eplb.
    "VLLM_ASCEND_ENABLE_FUSED_MC2": lambda: int(os.getenv("VLLM_ASCEND_ENABLE_FUSED_MC2", "0")),
    # DEPRECATED: VLLM_ASCEND_BALANCE_SCHEDULING env var will be removed in a future release.
    # Use --additional-config '{"enable_balance_scheduling": true}' instead.
    "VLLM_ASCEND_BALANCE_SCHEDULING": lambda: bool(int(os.getenv("VLLM_ASCEND_BALANCE_SCHEDULING", "0"))),
    # use fused op transpose_kv_cache_by_block, default is True
    "VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK": lambda: bool(
        int(os.getenv("VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK", "1"))
    ),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # Which kv_cache_group_ids have TP-rank-identical content (e.g. an
    # MLA/DSA latent cache group) and may use the "TP rank 0 reads from the
    # remote KV store, then HCCS-broadcasts to the other TP ranks"
    # optimization in the AscendStore (Mooncake) KV pool recv path, instead
    # of every TP rank independently reading its own shard over RDMA.
    # "" (default): disabled. "all": every kv_cache_group_id is treated as
    # replicated. "0,2": only kv_cache_group_ids 0 and 2.
    # WARNING: only set this for groups that are actually byte-identical
    # across TP ranks; setting it for an ordinary TP-sharded KV group (e.g.
    # GQA/MHA heads) will silently serve rank 0's shard to every rank. Also
    # ignored whenever dcp_size > 1.
    "VLLM_ASCEND_KV_TP_BROADCAST_GROUPS": lambda: os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_GROUPS", ""),
    # Per-call shard size (bytes) used by VLLM_ASCEND_KV_TP_BROADCAST_GROUPS:
    # each block's broadcast is split into chunks of at most this size and
    # issued back-to-back on a dedicated NPU stream, so the pipeline can
    # overlap issuing the next shard with the previous shard's HCCS
    # transfer instead of fully serializing them from the host/Python side.
    "VLLM_ASCEND_KV_TP_BROADCAST_SHARD_BYTES": lambda: int(
        os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_SHARD_BYTES", str(8 * 1024 * 1024))
    ),
    # packed, direct or adxl_read. Default packed. Non-secret.
    "VLLM_ASCEND_KV_TP_BROADCAST_MODE": lambda: os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_MODE", "packed"),
    # positive HBM staging capacity in bytes. Default 33554432. Non-secret.
    "VLLM_ASCEND_KV_TP_BROADCAST_PACK_BYTES": lambda: os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_PACK_BYTES", "33554432"),
    # 1: require initialization, 0: allow agreed startup fallback. Default 1. Non-secret.
    "VLLM_ASCEND_KV_TP_BROADCAST_STRICT": lambda: os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_STRICT", "1"),
    # positive control group timeout in seconds. Default 120. Non-secret.
    "VLLM_ASCEND_KV_TP_BROADCAST_CONTROL_TIMEOUT": lambda: os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_CONTROL_TIMEOUT", "120"),
    # source rank within this TP group. Default 0. Non-secret.
    "VLLM_ASCEND_KV_TP_BROADCAST_ROOT_RANK": lambda: os.getenv("VLLM_ASCEND_KV_TP_BROADCAST_ROOT_RANK", "0"),
    # local path to the ADXL wrapper library. Default empty. Non-secret.
    "VLLM_ASCEND_KV_ADXL_LIB": lambda: os.getenv("VLLM_ASCEND_KV_ADXL_LIB", ""),
    # optional local endpoint IP. Default empty. Non-secret.
    "VLLM_ASCEND_KV_ADXL_IP": lambda: os.getenv("VLLM_ASCEND_KV_ADXL_IP", ""),
    # 0 or 1, enable pipelined peer reads. Default 0. Non-secret.
    "VLLM_ASCEND_KV_ADXL_PIPE2": lambda: os.getenv("VLLM_ASCEND_KV_ADXL_PIPE2", "0"),
    # optional JSON with depth and weights or chunk_bytes. Default empty. Non-secret.
    "VLLM_ASCEND_KV_ADXL_STREAM": lambda: os.getenv("VLLM_ASCEND_KV_ADXL_STREAM", ""),
    # first batch percentage, 0..100. Default 50. Non-secret.
    "VLLM_ASCEND_KV_ADXL_FIRST_PCT": lambda: os.getenv("VLLM_ASCEND_KV_ADXL_FIRST_PCT", "50"),
    # native connect/read timeout, 1..2147483647 ms. Default 30000. Non-secret.
    "VLLM_ASCEND_KV_ADXL_TIMEOUT_MS": lambda: os.getenv("VLLM_ASCEND_KV_ADXL_TIMEOUT_MS", "30000"),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
