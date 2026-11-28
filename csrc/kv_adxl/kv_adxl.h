// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>

#define KV_ADXL_ABI_VERSION 1u
#ifdef __cplusplus
extern "C" {
#endif
uint32_t kv_abi_version(void);
const char *kv_error(void);
int kv_open(const char *endpoint, const uint64_t *addresses, const uint64_t *lengths,
            size_t count, void **out);
int kv_connect(void *handle, const char *endpoint, int timeout_ms);
int kv_read(void *handle, const uint64_t *dst, const uint64_t *src, const uint64_t *lengths,
            size_t first, size_t end, int timeout_ms);
int kv_close(void *handle);
#ifdef __cplusplus
}
#endif
