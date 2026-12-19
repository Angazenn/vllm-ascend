# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit and NPU tests for Ascend extensible KV cache support."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.kv_transfer import KVCacheAccess
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache, pad_kv_cache_segments
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.worker.v2.attn_utils import (
    create_committed_kv_cache_runtime_views,
    create_kv_cache_runtime_views,
    extensible_kv_cache_unsupported_reason_for_layers,
)


class _FakeMambaBackend:
    """Minimal Mamba backend placeholder (no get_runtime_shapes_and_dtypes)."""


class _FakeContiguousBackend:
    supports_unified_kv_cache = True
    uses_contiguous_cache_components = True

    @classmethod
    def get_runtime_shapes_and_dtypes(cls, spec, num_blocks, layout=KVCacheLayout.LBNHC, kernel_block_size=None):
        return AscendAttentionBackend.get_runtime_shapes_and_dtypes(
            spec, num_blocks, layout=layout, kernel_block_size=kernel_block_size
        )


@dataclass
class _FakeExtensibleBuffer:
    backing: torch.Tensor
    segment_offsets: list[int]
    segment_committed: list[int]

    def segment_view(self, index: int) -> torch.Tensor:
        start = self.segment_offsets[index]
        size = self.segment_committed[index]
        # Build a storage-scoped tensor at the exact same address by copying into
        # a narrow slice check; on CPU we verify exact pointer invariance using a
        # real slice + verify committed nbytes separately on NPU VMM.
        return self.backing[start : start + size]


class _FakeExtensibleKVCache:
    """CPU stand-in mirroring ExtensibleKVCache._locate & segment_view contract."""

    def __init__(
        self,
        backing: torch.Tensor,
        segment_offsets: list[int],
        segment_strides: list[int],
        num_committed_blocks: int,
    ) -> None:
        self.segment_offsets = segment_offsets
        self.segment_strides = segment_strides
        self.num_committed_blocks = num_committed_blocks
        self.buffer = _FakeExtensibleBuffer(
            backing=backing,
            segment_offsets=segment_offsets,
            segment_committed=[num_committed_blocks * stride for stride in segment_strides],
        )

    def _locate(self, start: int) -> tuple[int, int]:
        from bisect import bisect_right

        segment = bisect_right(self.segment_offsets, start) - 1
        return segment, start - self.segment_offsets[segment]


def _build_hybrid_qwen35_fixture(capacity_blocks: int, granule: int = 4096):
    """Build a Qwen3.5/3.6-like hybrid (2 FullAttention + 4 Mamba overlaid) layout."""
    attn_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=32,
        dtype=torch.bfloat16,
    )
    # Two state components (conv + ssm) matching Qwen3.5/3.6 GDN geometry on a small scale.
    mamba_spec = MambaSpec(
        shapes=((4, 32), (2, 16, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=16,
    )
    page_size = max(attn_spec.page_size_bytes, mamba_spec.page_size_bytes)
    attn_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=32,
        dtype=torch.bfloat16,
        page_size_padded=page_size if attn_spec.page_size_bytes < page_size else None,
    )
    mamba_spec = MambaSpec(
        shapes=((4, 32), (2, 16, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=16,
        page_size_padded=page_size if mamba_spec.page_size_bytes < page_size else None,
    )

    attn_layers = ["attn.0", "attn.1"]
    mamba_layers = ["mamba.0", "mamba.1", "mamba.2", "mamba.3"]
    layer_stride = capacity_blocks * page_size
    total_size = len(mamba_layers) * layer_stride
    kv_cache_config = KVCacheConfig(
        num_blocks=capacity_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=total_size,
                layers=attn_layers,
                layer_stride=layer_stride,
                block_stride=page_size,
                offset=0,
            ),
            KVCacheTensor(
                size=total_size,
                layers=mamba_layers,
                layer_stride=layer_stride,
                block_stride=page_size,
                offset=0,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(attn_layers, attn_spec),
            KVCacheGroupSpec(mamba_layers, mamba_spec),
        ],
    )
    padded_config = pad_kv_cache_segments(kv_cache_config, KVCacheLayout.LBNHC, granule)
    attn_groups = [
        AttentionGroup(
            backend=AscendAttentionBackend,
            layer_names=attn_layers,
            kv_cache_spec=attn_spec,
            kv_cache_group_id=0,
        ),
        AttentionGroup(
            backend=_FakeMambaBackend,
            layer_names=mamba_layers,
            kv_cache_spec=mamba_spec,
            kv_cache_group_id=1,
        ),
    ]
    return padded_config, attn_groups, [16, 16], page_size


def test_committed_hybrid_runtime_views_preserve_addresses_and_data():
    """Committed views must keep identical pointers/strides and isolate writes."""
    capacity_blocks = 8
    committed_blocks = 5
    granule = 65536
    padded_config, attn_groups, kernel_block_sizes, page_size = _build_hybrid_qwen35_fixture(
        capacity_blocks=capacity_blocks, granule=granule
    )
    backing_size = padded_config.kv_cache_tensors[0].size
    seg_stride = round_up(capacity_blocks * page_size, granule)
    assert backing_size == 4 * seg_stride

    backing = torch.zeros(backing_size, dtype=torch.uint8)
    full_views = create_kv_cache_runtime_views(
        padded_config,
        backing,
        attn_groups,
        kernel_block_sizes,
        shared_layers={},
        layout=KVCacheLayout.LBNHC,
        disallow_contiguous=True,
    )

    # Write distinct sentinels into non-overlapping blocks across overlaid groups:
    # blocks 0..1 owned by attention, blocks 2..4 owned by mamba (same scheduler invariant).
    for idx, layer in enumerate(["attn.0", "attn.1"]):
        k_view, v_view = full_views[layer]
        assert k_view.shape[0] == capacity_blocks
        assert v_view.shape[0] == capacity_blocks
        k_view[0].fill_(10.0 + idx)
        v_view[1].fill_(20.0 + idx)
    for idx, layer in enumerate(["mamba.0", "mamba.1", "mamba.2", "mamba.3"]):
        conv_view, ssm_view = full_views[layer]
        assert conv_view.shape[0] == capacity_blocks
        assert ssm_view.shape[0] == capacity_blocks
        conv_view[2].fill_(30.0 + idx)
        ssm_view[4].fill_(40.0 + idx)

    committed_config = KVCacheConfig(
        num_blocks=committed_blocks,
        kv_cache_tensors=padded_config.kv_cache_tensors,
        kv_cache_groups=padded_config.kv_cache_groups,
    )
    fake_extensible = _FakeExtensibleKVCache(
        backing=backing,
        segment_offsets=[i * seg_stride for i in range(4)],
        segment_strides=[page_size] * 4,
        num_committed_blocks=committed_blocks,
    )
    committed_views = create_committed_kv_cache_runtime_views(
        committed_config,
        fake_extensible,
        attn_groups,
        kernel_block_sizes,
        shared_layers={},
        layout=KVCacheLayout.LBNHC,
    )

    for layer_name, full_parts in full_views.items():
        committed_parts = committed_views[layer_name]
        assert len(committed_parts) == len(full_parts)
        for full_t, committed_t in zip(full_parts, committed_parts, strict=True):
            assert committed_t.data_ptr() == full_t.data_ptr()
            assert committed_t.stride() == full_t.stride()
            assert committed_t.shape == (committed_blocks, *full_t.shape[1:])

    for idx, layer in enumerate(["attn.0", "attn.1"]):
        k_view, v_view = committed_views[layer]
        assert torch.all(k_view[0] == 10.0 + idx)
        assert torch.all(v_view[1] == 20.0 + idx)
    for idx, layer in enumerate(["mamba.0", "mamba.1", "mamba.2", "mamba.3"]):
        conv_view, ssm_view = committed_views[layer]
        assert torch.all(conv_view[2] == 30.0 + idx)
        assert torch.all(ssm_view[4] == 40.0 + idx)


def test_contiguous_cache_components_rejected_for_extensible():
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    page_size = spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * page_size,
                layers=["layer.0"],
                layer_stride=4 * page_size,
                block_stride=page_size,
                offset=0,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
    )
    backing = torch.zeros(4 * page_size, dtype=torch.uint8)
    group = AttentionGroup(
        backend=_FakeContiguousBackend,
        layer_names=["layer.0"],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
    )
    with pytest.raises(NotImplementedError, match="contiguous cache components"):
        create_kv_cache_runtime_views(
            config,
            backing,
            [group],
            [16],
            shared_layers={},
            disallow_contiguous=True,
        )


def test_platform_and_layer_eligibility_gates():
    base_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text")),
        cache_config=SimpleNamespace(kv_cache_layout=None),
        attention_config=SimpleNamespace(hisparse_config=None),
        additional_config={},
        kv_transfer_config=None,
    )
    fake_profile_std = SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.STANDARD)
    fake_profile_310p = SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.COMPATIBILITY)

    with patch("vllm_ascend.platform.get_current_hardware_profile", return_value=fake_profile_std):
        assert NPUPlatform.extensible_kv_cache_unsupported_reason(base_vllm_config, KVCacheAccess.IN_PROCESS) is None
        assert (
            NPUPlatform.extensible_kv_cache_unsupported_reason(base_vllm_config, KVCacheAccess.REGISTERS) is not None
        )

    with patch("vllm_ascend.platform.get_current_hardware_profile", return_value=fake_profile_310p):
        reason_310p = NPUPlatform.extensible_kv_cache_unsupported_reason(base_vllm_config, KVCacheAccess.IN_PROCESS)
        assert reason_310p is not None and "310P" in reason_310p

    attn_spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    mamba_spec = MambaSpec(shapes=((4, 32), (2, 16, 16)), dtypes=(torch.bfloat16, torch.float32), block_size=16)
    layer_configs = {
        "attn.0": KVCacheLayerConfig(manager_config=SimpleNamespace(manager_cls=object), spec=attn_spec),
        "mamba.0": KVCacheLayerConfig(manager_config=SimpleNamespace(manager_cls=object), spec=mamba_spec),
    }
    fake_layers = {
        "attn.0": SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend),
        "mamba.0": SimpleNamespace(get_attn_backend=lambda: _FakeMambaBackend),
    }
    fake_ascend_cfg = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))

    with (
        patch("vllm_ascend.worker.v2.attn_utils.get_layers_from_vllm_config", return_value=fake_layers),
        patch("vllm_ascend.worker.v2.attn_utils.get_ascend_config", return_value=fake_ascend_cfg),
    ):
        assert extensible_kv_cache_unsupported_reason_for_layers(base_vllm_config, layer_configs) is None

        non_unified_cfg = SimpleNamespace(
            **{
                **base_vllm_config.__dict__,
                "model_config": SimpleNamespace(hf_text_config=SimpleNamespace(model_type="llama")),
            }
        )
        reason_non_unified = extensible_kv_cache_unsupported_reason_for_layers(non_unified_cfg, layer_configs)
        assert reason_non_unified is not None and "unified KV cache" in reason_non_unified

        fake_layers_contig = {
            **fake_layers,
            "attn.0": SimpleNamespace(get_attn_backend=lambda: _FakeContiguousBackend),
        }
        with patch("vllm_ascend.worker.v2.attn_utils.get_layers_from_vllm_config", return_value=fake_layers_contig):
            reason_contig = extensible_kv_cache_unsupported_reason_for_layers(base_vllm_config, layer_configs)
            assert reason_contig is not None and "contiguous" in reason_contig


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Requires Ascend NPU runtime",
)
def test_ascend_vmm_extensible_kv_cache_npu_lifecycle():
    """Real Ascend NPU VMM test: reserve, commit, extend, rebind, sleep/wake, free."""
    from vllm.utils.extensible_tensor import granule_size
    from vllm.utils.vmm_driver import get_vmm_driver, vmm_unavailable_reason

    from vllm_ascend.device_allocator.vmm_driver import AscendVmmDriver

    assert vmm_unavailable_reason() is None
    driver = get_vmm_driver()
    assert isinstance(driver, AscendVmmDriver)

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    granule = granule_size(0)
    assert granule > 0

    # Verify torch.accelerator hooks consumed by extensible_kv_cache.py & warmup.py.
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats(device)
    stats = torch.accelerator.memory_stats(device)
    assert "allocated_bytes.all.peak" in stats
    assert "reserved_bytes.all.current" in stats
    free_before, total = torch.accelerator.get_memory_info(device)
    assert total > 0

    capacity_blocks = 64
    committed_blocks = 12
    padded_config, attn_groups, kernel_block_sizes, page_size = _build_hybrid_qwen35_fixture(
        capacity_blocks=capacity_blocks, granule=granule
    )

    kv_cache = ExtensibleKVCache(padded_config, device, KVCacheLayout.LBNHC)
    try:
        full_buf = kv_cache.allocate(padded_config.kv_cache_tensors[0].size)
        assert kv_cache.num_committed_blocks == 1
        assert kv_cache.physical_bytes == 4 * granule
        assert full_buf.device == device

        full_views = create_kv_cache_runtime_views(
            padded_config,
            full_buf,
            attn_groups,
            kernel_block_sizes,
            shared_layers={},
            layout=KVCacheLayout.LBNHC,
            disallow_contiguous=True,
        )

        # Extend to committed_blocks and write into blocks beyond block 0.
        kv_cache.commit(committed_blocks)
        assert kv_cache.num_committed_blocks == committed_blocks
        for idx, layer in enumerate(["attn.0", "attn.1"]):
            k_view, v_view = full_views[layer]
            k_view[3].fill_(float(idx + 1))
            v_view[5].fill_(float(idx + 10))
        for idx, layer in enumerate(["mamba.0", "mamba.1", "mamba.2", "mamba.3"]):
            conv_view, ssm_view = full_views[layer]
            conv_view[7].fill_(float(idx + 20))
            ssm_view[11].fill_(float(idx + 30))
        torch.npu.synchronize()

        # Rebuild committed runtime views and verify exact address + storage scoping.
        committed_config = KVCacheConfig(
            num_blocks=committed_blocks,
            kv_cache_tensors=padded_config.kv_cache_tensors,
            kv_cache_groups=padded_config.kv_cache_groups,
        )
        committed_views = create_committed_kv_cache_runtime_views(
            committed_config,
            kv_cache,
            attn_groups,
            kernel_block_sizes,
            shared_layers={},
            layout=KVCacheLayout.LBNHC,
        )
        expected_seg_bytes = committed_blocks * page_size
        for layer_name, full_parts in full_views.items():
            for full_t, committed_t in zip(full_parts, committed_views[layer_name], strict=True):
                assert committed_t.data_ptr() == full_t.data_ptr()
                assert committed_t.stride() == full_t.stride()
                assert committed_t.shape[0] == committed_blocks
                assert committed_t.untyped_storage().nbytes() == expected_seg_bytes

        assert torch.all(committed_views["attn.0"][0][3] == 1.0)
        assert torch.all(committed_views["attn.1"][1][5] == 11.0)
        assert torch.all(committed_views["mamba.2"][0][7] == 22.0)
        assert torch.all(committed_views["mamba.3"][1][11] == 33.0)

        # Sleep / wake cycle: release_physical drops pages, recommit maps zeroed pages at same VA.
        kv_cache.release_physical()
        assert kv_cache.physical_bytes == 0
        kv_cache.recommit()
        assert kv_cache.num_committed_blocks == committed_blocks
        assert torch.all(committed_views["attn.0"][0][3] == 0.0)
        assert torch.all(committed_views["mamba.3"][1][11] == 0.0)
    finally:
        kv_cache.free()
        torch.npu.synchronize()

    free_after, _ = torch.accelerator.get_memory_info(device)
    # Allow tiny noise from torch/CANN lazy init while confirming VMM HBM was returned.
    assert abs(free_after - free_before) <= 16 * 1024 * 1024
