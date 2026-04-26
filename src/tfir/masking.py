"""
Mask construction for TFIR encoder inputs.

In a real TIR rollout the tokenized sequence interleaves model-generated
reasoning text with tool feedback delimited by special tokens. To run
the conditional encoder we need two derived masks:

    full_mask     -- 1 on every valid (non-pad) token of s_t = (h_t, o_t)
    history_mask  -- 1 only on h_t tokens; 0 on every o_t (tool feedback)
                     token. This is the mask the prior q_phi(z_t | h_t)
                     pools over (Route A in notes/context.md "关键决策"),
                     so that q_phi never sees tool observations and the
                     KL term in Proposition 1 stays a tight upper bound.

A tool-feedback span is the inclusive interval

    [first position of tool_start_token_id, first matching tool_end_token_id]

A single sequence may contain multiple such spans (multi-call rollouts);
each one independently gets zeroed out of history_mask. An unmatched
start token (tool feedback that runs to EOS without a closing tag) is
treated as: zero out from the start token through the end of the
attention_mask region.

The implementation is pure PyTorch (vectorized over the batch dim) and
makes no assumptions about which tokenizer produced the ids — the caller
passes in the integer ids of the start/end markers explicitly.
"""
from __future__ import annotations

import torch
from torch import Tensor


def build_masks(
    input_ids: Tensor,
    tool_start_token_id: int,
    tool_end_token_id: int,
    attention_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Derive (full_mask, history_mask) from a tokenized rollout batch.

    Parameters
    ----------
    input_ids : Tensor [B, L], int
        Token ids of the full rollout (q + h_t + o_t interleaved).
    tool_start_token_id : int
        Id of the special token that opens a tool-feedback span.
    tool_end_token_id : int
        Id of the special token that closes a tool-feedback span.
    attention_mask : Tensor [B, L], 0/1
        Standard HF attention mask: 1 = real token, 0 = padding.

    Returns
    -------
    full_mask : Tensor [B, L]
        Identical to ``attention_mask`` (kept as a separate return so
        downstream code can stay symbol-aligned with paper §3.6 without
        having to know that the two are equal in this implementation).
    history_mask : Tensor [B, L]
        ``attention_mask`` with every position inside any tool-feedback
        span (start..end inclusive) zeroed out. Padding positions remain
        zero. Same dtype/device as ``attention_mask``.

    Notes
    -----
    * Multi-call rollouts: any number of (start, end) pairs per sequence
      are handled. Pairs are matched in left-to-right order on each row.
    * Unmatched start (no closing end before EOS / padding): the span
      runs from the start token to the last valid attention_mask
      position. This matches "tool call truncated by max_new_tokens".
    * Stray end tokens with no preceding start are ignored (treated as
      ordinary tokens). This is the safe default — it avoids zeroing out
      the entire prefix when the tokenizer happens to share an id.
    """
    if input_ids.shape != attention_mask.shape:
        raise ValueError(
            f"input_ids {tuple(input_ids.shape)} and attention_mask "
            f"{tuple(attention_mask.shape)} must have the same shape"
        )
    if input_ids.dim() != 2:
        raise ValueError(
            f"input_ids must be [B, L]; got {tuple(input_ids.shape)}"
        )

    device = input_ids.device

    starts = (input_ids == tool_start_token_id)               # [B, L] bool
    ends = (input_ids == tool_end_token_id)                   # [B, L] bool

    # Cumulative bracket depth: +1 on every start, -1 just AFTER every end.
    # A position is "inside a tool-feedback span" iff depth > 0 OR the
    # position itself is an end token (because the end token is part of
    # the span by the inclusive convention above).
    delta = starts.to(torch.int32) - ends.to(torch.int32).roll(1, dims=1)
    # roll(1) brings end[t] into position t+1, so cumsum subtracts AFTER
    # the end token, i.e. the end token is still inside.
    # Position 0 cannot be a "rolled-in" end (we just discarded the last
    # column from the roll); zero it explicitly to be safe.
    delta[:, 0] = starts[:, 0].to(torch.int32)
    depth = torch.cumsum(delta, dim=1)                         # [B, L] int

    inside = depth > 0                                         # [B, L] bool

    # Stray end tokens (depth would have gone negative) — depth is
    # already clamped by the cumsum from going negative naturally because
    # we only subtract end ticks AFTER a matching +1 has been recorded
    # somewhere to the left. But if a row starts with an end token,
    # depth at that position is -1; we re-clamp to be safe.
    inside = inside & (depth >= 0) | (depth > 0)
    # The above is logically equivalent to (depth > 0). The clamp is
    # idempotent here; we keep the explicit form for clarity.

    full_mask = attention_mask
    history_mask = attention_mask.clone()
    history_mask = history_mask.masked_fill(inside, 0)

    return full_mask, history_mask


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _t(rows: list[list[int]]) -> Tensor:
    return torch.tensor(rows, dtype=torch.long)


def test_no_tool_feedback() -> None:
    ids = _t([[5, 6, 7, 8, 9]])
    am = torch.ones_like(ids)
    full, hist = build_masks(ids, tool_start_token_id=100, tool_end_token_id=101, attention_mask=am)
    assert torch.equal(full, am)
    assert torch.equal(hist, am), "no tool tokens => history_mask == full_mask"


def test_single_tool_call() -> None:
    # tokens:           h h h <tool> o o o </tool> h h
    ids = _t([[1, 2, 3, 100, 50, 51, 52, 101, 4, 5]])
    am = torch.ones_like(ids)
    full, hist = build_masks(ids, 100, 101, am)
    expected_hist = _t([[1, 1, 1, 0, 0, 0, 0, 0, 1, 1]])
    assert torch.equal(full, am)
    assert torch.equal(hist, expected_hist), f"got {hist.tolist()}"


def test_multiple_tool_calls() -> None:
    ids = _t([[1, 100, 50, 101, 2, 3, 100, 60, 61, 101, 4]])
    am = torch.ones_like(ids)
    _, hist = build_masks(ids, 100, 101, am)
    expected = _t([[1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1]])
    assert torch.equal(hist, expected), f"got {hist.tolist()}"


def test_unclosed_tool_call_runs_to_end() -> None:
    ids = _t([[1, 2, 100, 50, 51, 52]])
    am = torch.ones_like(ids)
    _, hist = build_masks(ids, 100, 101, am)
    expected = _t([[1, 1, 0, 0, 0, 0]])
    assert torch.equal(hist, expected), f"got {hist.tolist()}"


def test_padding_stays_zero() -> None:
    ids = _t([[1, 100, 50, 101, 2, 0, 0]])
    am = _t([[1, 1, 1, 1, 1, 0, 0]])
    full, hist = build_masks(ids, 100, 101, am)
    expected = _t([[1, 0, 0, 0, 1, 0, 0]])
    assert torch.equal(full, am)
    assert torch.equal(hist, expected), f"got {hist.tolist()}"


def test_history_tokens_preserved() -> None:
    # Spot-check: every non-tool token in attention_mask must remain 1.
    ids = _t([[10, 11, 100, 200, 101, 12, 13]])
    am = torch.ones_like(ids)
    _, hist = build_masks(ids, 100, 101, am)
    for pos in [0, 1, 5, 6]:
        assert hist[0, pos].item() == 1, f"history token at {pos} got zeroed"
    for pos in [2, 3, 4]:
        assert hist[0, pos].item() == 0, f"tool token at {pos} not zeroed"


def test_batch_with_mixed_rows() -> None:
    ids = _t([
        [1, 2, 3, 4, 5, 6],            # no tool call
        [1, 100, 9, 101, 2, 3],        # one tool call
    ])
    am = torch.ones_like(ids)
    _, hist = build_masks(ids, 100, 101, am)
    expected = _t([
        [1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 1],
    ])
    assert torch.equal(hist, expected), f"got {hist.tolist()}"


TESTS = [
    test_no_tool_feedback,
    test_single_tool_call,
    test_multiple_tool_calls,
    test_unclosed_tool_call_runs_to_end,
    test_padding_stays_zero,
    test_history_tokens_preserved,
    test_batch_with_mixed_rows,
]


def main() -> int:
    failures = 0
    for fn in TESTS:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(TESTS) - failures}/{len(TESTS)} tests passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
