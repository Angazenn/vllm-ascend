# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CANN Virtual Memory Management (VMM) driver for Ascend extensible KV caches."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.utils.vmm_driver import VmmDriver

if TYPE_CHECKING:
    import torch


class AscendVmmDriver(VmmDriver):
    """Ascend CANN VMM driver backed by `vllm_ascend.vllm_ascend_vmm`."""

    def __init__(self) -> None:
        from vllm_ascend import vllm_ascend_vmm  # type: ignore[attr-defined]

        self._ext = vllm_ascend_vmm

    def ensure_context(self, device_index: int) -> None:
        import torch

        torch.npu.set_device(device_index)
        self._ext.ensure_context(device_index)

    def granularity(self, device_index: int, export_handle_types: int = 0) -> int:
        if export_handle_types:
            raise RuntimeError("Ascend VMM does not support exportable handle types.")
        return int(self._ext.vmm_granularity(device_index))

    def reserve(self, size: int) -> int:
        return int(self._ext.vmm_reserve(size))

    def free_reserved(self, ptr: int, size: int) -> None:
        del size
        self._ext.vmm_free_reserved(ptr)

    def create(self, size: int, device_index: int, export_handle_types: int = 0) -> int:
        if export_handle_types:
            raise RuntimeError("Ascend VMM does not support exportable handle types.")
        return int(self._ext.vmm_create(size, device_index))

    def map(self, ptr: int, size: int, handle: int) -> None:
        self._ext.vmm_map(ptr, size, handle)

    def set_access(self, ptr: int, size: int, device_index: int) -> None:
        # aclrtMapMem already grants local device read/write access on Ascend.
        del ptr, size, device_index

    def unmap(self, ptr: int, size: int) -> None:
        # aclrtUnmapMem unmaps the exact single chunk mapped at ptr by aclrtMapMem,
        # which matches _VirtualBuffer._handles 1-to-1.
        del size
        self._ext.vmm_unmap(ptr)

    def release(self, handle: int) -> None:
        self._ext.vmm_release(handle)

    def uint8_tensor(self, ptr: int, num_bytes: int, device_index: int) -> torch.Tensor:
        return self._ext.vmm_uint8_tensor_from_ptr(ptr, num_bytes, device_index)
