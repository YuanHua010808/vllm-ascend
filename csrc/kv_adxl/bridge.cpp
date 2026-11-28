// SPDX-License-Identifier: Apache-2.0
// Minimal C ABI for the in-process receive worker. All addresses are HBM.
#include "kv_adxl.h"
#include <acl/acl.h>
#if defined(KV_USE_HIXL)
#include <hixl/hixl.h>
namespace transport = hixl;
using Engine = hixl::Hixl;
#else
#include <adxl/adxl_engine.h>
namespace transport = adxl;
using Engine = adxl::AdxlEngine;
#endif
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string error;
void check(uint32_t code, const char* operation) {
    if (code) throw std::runtime_error(std::string(operation) + " returned " + std::to_string(code));
}
template<class F> int guarded(F f) noexcept {
    try { f(); return 0; }
    catch (const std::exception& e) { error = e.what(); }
    catch (...) { error = "unknown native exception"; }
    return -1;
}
struct Session {
    aclrtContext context{};
    Engine engine;
    std::vector<transport::MemHandle> handles;
    std::string peer;
    bool initialized = false;
    ~Session() {
        if (!initialized) return;
        if (!peer.empty()) engine.Disconnect(peer.c_str(), 1000);
        for (auto it = handles.rbegin(); it != handles.rend(); ++it) engine.DeregisterMem(*it);
        engine.Finalize();
    }
};
// Calls may originate from the vLLM worker or the background receive thread.
struct Context {
    aclrtContext old{};
    bool switched;
    explicit Context(aclrtContext context) {
        check(aclrtGetCurrentContext(&old), "get caller ACL context");
        switched = old != context;
        if (switched) check(aclrtSetCurrentContext(context), "set engine ACL context");
    }
    ~Context() { if (switched) aclrtSetCurrentContext(old); }
};
}
extern "C" {
uint32_t kv_abi_version(void) { return KV_ADXL_ABI_VERSION; }
const char* kv_error(void) { return error.c_str(); }
int kv_open(const char* endpoint, const uint64_t* addr, const uint64_t* len, size_t n, void** out) {
    return guarded([&] {
        if (!out) throw std::invalid_argument("missing output handle");
        *out = nullptr;
        if (!endpoint || !addr || !len || !n) throw std::invalid_argument("invalid registration");
        auto s = std::make_unique<Session>();
        check(aclrtGetCurrentContext(&s->context), "get engine ACL context");
        if (!s->context) throw std::runtime_error("missing current ACL context");
        std::map<transport::AscendString, transport::AscendString> options;
        options["AutoConnect"] = "0";
        options[transport::OPTION_BUFFER_POOL] = "0:0";
        check(s->engine.Initialize(endpoint, options), "Initialize");
        s->initialized = true;
        s->handles.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            transport::MemDesc m{};
            m.addr = addr[i]; m.len = len[i];
            transport::MemHandle h{};
            check(s->engine.RegisterMem(m, transport::MEM_DEVICE, h), "RegisterMem");
            s->handles.push_back(h);
        }
        *out = s.release();
    });
}
int kv_connect(void* handle, const char* peer, int timeout) {
    return guarded([&] {
        auto* s = static_cast<Session*>(handle);
        if (!s) throw std::invalid_argument("missing session");
        Context context(s->context);
        check(s->engine.Connect(peer, timeout), "Connect");
        s->peer = peer;
    });
}
int kv_read(void* handle, const uint64_t* dst, const uint64_t* src, const uint64_t* size,
            size_t first, size_t end, int timeout) {
    return guarded([&] {
        auto* s = static_cast<Session*>(handle);
        if (!s) throw std::invalid_argument("missing session");
        Context context(s->context);
        std::vector<transport::TransferOpDesc> ops;
        if (first > end || !dst || !src || !size) throw std::invalid_argument("invalid read descriptors");
        ops.reserve(end - first);
        for (auto i = first; i < end; ++i) {
            transport::TransferOpDesc op{};
            op.local_addr = dst[i]; op.remote_addr = src[i]; op.len = size[i];
            ops.push_back(op);
        }
        check(s->engine.TransferSync(s->peer.c_str(), transport::READ, ops, timeout), "TransferSync(READ)");
    });
}
int kv_close(void* handle) {
    return guarded([&] {
        auto* s = static_cast<Session*>(handle);
        if (!s) throw std::invalid_argument("missing session");
        Context context(s->context);
        delete s;
    });
}
}
