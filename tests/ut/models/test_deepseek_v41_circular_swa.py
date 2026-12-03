# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.circular_swa import build_circular_swa_plan

WINDOW = 128
RING = 144


def read_row(cache, plan, query, request=0):
    indices = plan.indices[query, 0, : plan.lengths[query, 0]].to(torch.int64)
    pages, offsets = indices // cache.shape[1], indices % cache.shape[1]
    return cache[plan.block_table[request, pages], offsets, 0, 0].tolist()


def test_wrapped_decode_preserves_history_after_draft_rejection():
    cache = torch.empty((4, RING, 1, 1), dtype=torch.int64)
    cache[3, torch.arange(144, 288) % RING, 0, 0] = torch.arange(144, 288)
    for positions in (torch.arange(288, 294), torch.arange(289, 295)):
        plan = build_circular_swa_plan(
            torch.tensor([[3]], dtype=torch.int32),
            torch.tensor([0, 6]),
            positions[-1:] + 1,
            positions,
            None,
            num_actual_tokens=6,
            window_size=WINDOW,
            ring_rows=RING,
        )
        cache.view(-1)[plan.ring_slots] = positions
        for query, position in enumerate(positions.tolist()):
            assert read_row(cache, plan, query) == list(range(position - WINDOW + 1, position + 1))


@pytest.mark.parametrize("replay_start", [0, 280])
def test_chunked_prefill_snapshots_history_before_ring_writes(replay_start):
    cache = torch.empty((2, RING, 1, 1), dtype=torch.int64)
    cache[1, torch.arange(144, 288) % RING, 0, 0] = torch.arange(144, 288)
    positions = torch.arange(288, 588)
    plan = build_circular_swa_plan(
        torch.tensor([[1]], dtype=torch.int32),
        torch.tensor([0, 300]),
        torch.tensor([588]),
        positions,
        torch.tensor([replay_start]),
        num_actual_tokens=300,
        window_size=WINDOW,
        ring_rows=RING,
        max_query_len=300,
    )
    assert plan.prefill is not None
    scratch = plan.prefill.clone_history(cache)
    scratch.view(-1)[plan.prefill.write_slots] = positions
    live = plan.ring_slots >= 0
    assert plan.ring_slots[live].unique().numel() == RING
    cache.view(-1)[plan.ring_slots[live]] = positions[live]
    for query, position in enumerate(positions.tolist()):
        assert read_row(scratch, plan, query) == list(range(max(replay_start, position - WINDOW + 1), position + 1))
    assert cache[1, torch.arange(588 - RING, 588) % RING, 0, 0].tolist() == list(range(588 - RING, 588))


def test_mixed_batch_uses_distinct_history_and_ignores_graph_padding():
    cache = torch.empty((4, RING, 1, 1), dtype=torch.int64)
    for block, end in ((1, 200), (3, 300)):
        history = torch.arange(end - RING, end)
        cache[block, history % RING, 0, 0] = history
    positions = torch.cat((torch.arange(200, 202), torch.arange(300, 460), torch.zeros(2, dtype=torch.int64)))
    plan = build_circular_swa_plan(
        torch.tensor([[1], [3], [0]], dtype=torch.int32),
        torch.tensor([0, 2, 162, 164]),
        torch.tensor([202, 460, 0]),
        positions,
        torch.tensor([0, 280, 0]),
        num_actual_tokens=162,
        window_size=WINDOW,
        ring_rows=RING,
        max_query_len=160,
    )
    assert plan.prefill is not None
    scratch = plan.prefill.clone_history(cache)
    live = plan.prefill.write_slots >= 0
    scratch.view(-1)[plan.prefill.write_slots[live]] = positions[live]
    assert read_row(scratch, plan, 1) == list(range(74, 202))
    assert read_row(scratch, plan, 2, request=1) == list(range(280, 301))
    assert read_row(scratch, plan, 161, request=1) == list(range(332, 460))
    assert plan.ring_slots[-2:].tolist() == [-1, -1]
    assert plan.lengths[-2:].flatten().tolist() == [0, 0]


def test_upstream_packed_plan_for_flash_1017(monkeypatch):
    from vllm_ascend.utils import vllm_version_is

    if vllm_version_is("0.34.0"):
        pytest.skip("V4.1 main512 requires vLLM main")

    from vllm.config import CacheConfig
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig

    from vllm_ascend.core.kv_cache_compat import legacy_manager_config
    from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec, AscendCircularSWASpec
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(cache_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    cache = CacheConfig(block_size=512, enable_prefix_caching=True)
    cache.kv_cache_layout = "BLHNC"
    runtime = SimpleNamespace(
        cache_config=cache,
        model_config=SimpleNamespace(supports_kv_cache_grouping=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=None,
    )
    swa_args = dict(block_size=128, window_size=WINDOW, head_size=512, dtype=torch.bfloat16, cache_dtype="auto")
    target = cache_config.make_swa_cache_spec(**swa_args, bounded_replay=True, circular=True)
    draft = cache_config.make_swa_cache_spec(**swa_args)
    state = AscendCircularBufferSpec(block_size=32, num_kv_heads=1, head_size=1024, head_size_v=0, dtype=torch.float32)
    specs = {f"model.layers.{i}.swa": target for i in range(40)}
    main = {}
    for layer, ratio in ((2, 2), (8, 2), (14, 2), (20, 1)):
        main[f"model.layers.{layer}.mla"] = cache_config.make_mla_cache_spec(
            block_size=512, head_size=512, compress_ratio=ratio
        )
        main[f"model.layers.{layer}.index"] = cache_config.make_index_cache_spec(
            block_size=512, head_size=128, compress_ratio=ratio
        )
    main["model.layers.20.folded_index"] = cache_config.make_folded_index_cache_spec(block_size=512)
    specs.update(main)
    specs.update({f"model.layers.{i}.state": state for i in (2, 8, 14)})
    specs.update({f"mtp.{i}.swa": draft for i in range(3)})
    inputs = {
        name: KVCacheLayerConfig(legacy_manager_config(spec), spec, is_draft=name.startswith("mtp."))
        for name, spec in specs.items()
    }
    builder = DefaultKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, inputs)
    ring_groups = [group for group in groups if isinstance(group.distinct_specs[0], AscendCircularSWASpec)]
    assert len(groups) == 10
    assert sorted(len(group.layer_names) for group in ring_groups) == [5, 5, 6, 6, 6, 6, 6]
    assert all(group.prefix_replay_tokens == WINDOW and not group.prefix_cacheable for group in ring_groups)
    assert [len(group.layer_names) for group in groups if group.block_size == 32] == [3]
    assert [len(group.layer_names) for group in groups if group.block_size == 128 and group not in ring_groups] == [3]
    assert [set(group.layer_names) for group in groups if group.block_size == 512] == [set(main)]

    plan = builder.get_kv_cache_config_from_groups(runtime, groups, 2)
    assert target.num_states == RING and target.page_size_bytes == 78336
    assert resolve_kv_cache_block_sizes(plan, runtime) == (512, 128)
    pages = sorted(
        (desc.offset + i * desc.layer_stride, main[name].unpadded_page_size_bytes)
        for desc in plan.kv_cache_tensors
        for i, name in enumerate(desc.layers)
        if name in main
    )
    cursor = 0
    for offset, size in pages:
        assert offset == cursor
        cursor += size
    assert cursor == 531456
    assert {desc.block_stride for desc in plan.kv_cache_tensors} == {cursor}
