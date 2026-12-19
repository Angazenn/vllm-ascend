// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// CANN Virtual Memory Management (VMM) primitives for Ascend Extensible KV Cache.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/extension.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace {

std::string acl_error_message(const char* op, aclError err) {
    const char* recent = aclGetRecentErrMsg();
    std::string msg = std::string(op) + " failed with aclError=" + std::to_string(static_cast<int>(err));
    if (recent != nullptr && recent[0] != '\0') {
        msg += " (";
        msg += recent;
        msg += ")";
    }
    return msg;
}

void check_acl(aclError err, const char* op) {
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(acl_error_message(op, err));
    }
}

void ensure_context(int device_index) {
    int32_t current_device = -1;
    aclError err = aclrtGetDevice(&current_device);
    if (err != ACL_SUCCESS || current_device != device_index) {
        check_acl(aclrtSetDevice(device_index), "aclrtSetDevice");
    }
}

aclrtPhysicalMemProp make_device_mem_prop(int device_index) {
    aclrtPhysicalMemProp prop = {};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.id = static_cast<unsigned int>(device_index);
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.reserve = 0;
    return prop;
}

int64_t vmm_granularity(int device_index) {
    ensure_context(device_index);
    aclrtPhysicalMemProp prop = make_device_mem_prop(device_index);
    size_t granularity = 0;
    check_acl(
        aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity),
        "aclrtMemGetAllocationGranularity");
    return static_cast<int64_t>(granularity);
}

uint64_t vmm_reserve(int64_t size) {
    void* ptr = nullptr;
    check_acl(aclrtReserveMemAddress(&ptr, static_cast<size_t>(size), 0, nullptr, 0), "aclrtReserveMemAddress");
    return reinterpret_cast<uint64_t>(ptr);
}

void vmm_free_reserved(uint64_t ptr) {
    check_acl(aclrtReleaseMemAddress(reinterpret_cast<void*>(ptr)), "aclrtReleaseMemAddress");
}

uint64_t vmm_create(int64_t size, int device_index) {
    ensure_context(device_index);
    aclrtPhysicalMemProp prop = make_device_mem_prop(device_index);
    aclrtDrvMemHandle handle = nullptr;
    check_acl(aclrtMallocPhysical(&handle, static_cast<size_t>(size), &prop, 0), "aclrtMallocPhysical");
    return reinterpret_cast<uint64_t>(handle);
}

void vmm_map(uint64_t ptr, int64_t size, uint64_t handle) {
    check_acl(
        aclrtMapMem(
            reinterpret_cast<void*>(ptr),
            static_cast<size_t>(size),
            0,
            reinterpret_cast<aclrtDrvMemHandle>(handle),
            0),
        "aclrtMapMem");
}

void vmm_unmap(uint64_t ptr) {
    check_acl(aclrtUnmapMem(reinterpret_cast<void*>(ptr)), "aclrtUnmapMem");
}

void vmm_release(uint64_t handle) {
    check_acl(aclrtFreePhysical(reinterpret_cast<aclrtDrvMemHandle>(handle)), "aclrtFreePhysical");
}

at::Tensor vmm_uint8_tensor_from_ptr(uint64_t ptr, int64_t num_bytes, int device_index) {
    const c10::Device npu_device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index));
    c10_npu::NPUGuard guard(npu_device);
    const auto options = at::TensorOptions().dtype(at::kByte).device(npu_device);
    if (num_bytes == 0) {
        return at::empty({0}, options);
    }
    // No-op deleter: ExtensibleTensor owns the backing VMM virtual reservation.
    auto noop_deleter = [](void*) {};
    std::vector<int64_t> sizes = {num_bytes};
    std::vector<int64_t> strides = {1};
    return at_npu::native::from_blob(
        reinterpret_cast<void*>(ptr), sizes, strides, 0, noop_deleter, options, npu_device);
}

}  // namespace

PYBIND11_MODULE(vllm_ascend_vmm, m) {
    m.def("ensure_context", &ensure_context, "Ensure the ACL context for device_index is current.");
    m.def("vmm_granularity", &vmm_granularity, "Query minimum CANN VMM allocation granularity in bytes.");
    m.def("vmm_reserve", &vmm_reserve, "Reserve a contiguous CANN VMM virtual address range.");
    m.def("vmm_free_reserved", &vmm_free_reserved, "Release a reserved CANN VMM virtual address range.");
    m.def("vmm_create", &vmm_create, "Allocate a physical HBM memory handle.");
    m.def("vmm_map", &vmm_map, "Map a physical memory handle into a reserved virtual address.");
    m.def("vmm_unmap", &vmm_unmap, "Unmap the physical chunk mapped at virPtr.");
    m.def("vmm_release", &vmm_release, "Free a physical HBM memory handle.");
    m.def("vmm_uint8_tensor_from_ptr", &vmm_uint8_tensor_from_ptr, "Wrap a VMM device pointer as a uint8 NPU tensor.");
}
