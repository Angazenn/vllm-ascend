# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Address packed V4.1 SWA rings independently of the main KV block tables."""

from dataclasses import dataclass

import torch


@dataclass
class CircularSWAPrefill:
    """Temporary paged view of the history and all rows in the current chunk."""

    num_pages: int
    history_pages: torch.Tensor
    history_blocks: torch.Tensor
    history_offsets: torch.Tensor
    write_slots: torch.Tensor

    def clone_history(self, ring: torch.Tensor) -> torch.Tensor:
        page_rows = self.history_offsets.shape[1]
        cache = ring.new_empty((self.num_pages, page_rows, *ring.shape[2:]))
        cache[self.history_pages] = ring[self.history_blocks[:, None], self.history_offsets]
        return cache


@dataclass
class CircularSWAPlan:
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    indices: torch.Tensor
    lengths: torch.Tensor
    ring_slots: torch.Tensor
    prefill: CircularSWAPrefill | None


def build_circular_swa_plan(
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    replay_start: torch.Tensor | None,
    *,
    num_actual_tokens: int,
    window_size: int,
    ring_rows: int,
    max_query_len: int = 0,
) -> CircularSWAPlan:
    """Produce per-query indices plus unique writes into the persistent ring."""
    ends = query_start_loc[1:]
    query_lens = ends - query_start_loc[:-1]
    rows = torch.arange(positions.numel(), device=positions.device)
    owners = (rows[:, None] >= ends[None, :]).sum(-1).clamp_max(seq_lens.numel() - 1)
    valid = (rows < num_actual_tokens) & (rows < ends[-1])
    ring_blocks = block_table[:, 0]
    floor = torch.zeros_like(seq_lens) if replay_start is None else replay_start
    positions = positions.to(torch.int64)
    starts = torch.maximum(positions - window_size + 1, floor[owners]).clamp_min(0)
    lengths = torch.where(valid, (positions - starts + 1).clamp_min(0), 0)
    window = starts[:, None] + torch.arange(window_size, device=positions.device)
    # Old rows in a long prefill chunk can alias newer rows at the same slot.
    # Publish only the last ring_rows positions to the persistent cache.
    keep = valid & (positions >= seq_lens[owners] - ring_rows)
    ring_slots = torch.where(keep, ring_blocks[owners] * ring_rows + positions.remainder(ring_rows), -1)

    prefill = None
    if max_query_len + window_size - 1 > ring_rows:
        page_rows = window_size
        query_positions = seq_lens - query_lens
        history_start = torch.maximum(query_positions - window_size + 1, floor).clamp_min(0)
        view_lens = (seq_lens - history_start).clamp_min(0)
        pages_per_req = ((view_lens + page_rows - 1) // page_rows).clamp_min(1)
        first_pages = pages_per_req.cumsum(0) - pages_per_req
        max_pages_per_req = (max_query_len + window_size - 1 + page_rows - 1) // page_rows
        page_cols = torch.arange(max_pages_per_req, device=positions.device)
        read_table = (first_pages[:, None] + page_cols).to(torch.int32)
        read_table.masked_fill_(page_cols >= pages_per_req[:, None], 0)
        history_offsets = (history_start[:, None] + torch.arange(page_rows, device=positions.device)).remainder(
            ring_rows
        )
        new_slots = first_pages[owners] * page_rows + positions - history_start[owners]
        # ceil((q + W - 1) / W) <= 2 + q / W, including requests padded to one page.
        page_budget = 2 * seq_lens.numel() + (positions.numel() + page_rows - 1) // page_rows
        prefill = CircularSWAPrefill(
            page_budget, first_pages, ring_blocks, history_offsets, torch.where(valid, new_slots, -1)
        )
        read_indices = window - history_start[owners, None]
        read_lens = view_lens
    else:
        read_table = block_table[:, :1]
        read_indices = window.remainder(ring_rows)
        read_lens = seq_lens.clamp_max(ring_rows)

    visible = torch.arange(window_size, device=positions.device) < lengths[:, None]
    indices = torch.where(visible, read_indices, -1).to(torch.int32).unsqueeze(1)
    return CircularSWAPlan(read_table, read_lens, indices, lengths.to(torch.int32).unsqueeze(1), ring_slots, prefill)
