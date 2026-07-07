from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple


TieBreak = Tuple[str, ...]


@dataclass(frozen=True)
class ExactTopKMetadata:
    expansions: int
    stop_reason: str
    uniqK: int
    f_min_history: List[float]
    cost_K_history: List[float]
    final_fmin: Optional[float]
    final_costK_eval: Optional[float]


def _tie_key(cost: float, seq: Sequence[str], tie_break: TieBreak) -> Tuple:
    parts: List[object] = []
    for component in tie_break:
        if component == "cost":
            parts.append(cost)
        elif component == "len":
            parts.append(len(seq))
        elif component == "lex":
            parts.append(" ".join(seq))
        else:
            raise ValueError(f"Unknown tie-break component: {component}")
    return tuple(parts)


def enumerate_exact_topk(
    candidates_per_pos: List[List[str]],
    edge_cost_fn: Callable[[Optional[str], Optional[str], str, int], float],
    *,
    K_eval: int = 100,
    K_cap: int = 20000,
    stop_rule: str = "strict",  # "strict" | "none"
    tie_break: TieBreak = ("cost", "len", "lex"),
    max_expansions: Optional[int] = None,
) -> Tuple[List[Tuple[Tuple[str, ...], float]], ExactTopKMetadata]:
    """
    Enumerate Top-K sequences with a Dijkstra / k-shortest (best-first) search.

    "Exact" here means: exact Top-K *within the provided per-position candidate sets*,
    assuming all edge costs are non-negative (so partial costs are admissible lower bounds).

    Returns:
        sequences_with_cost: list of (sequence_tuple, total_cost) sorted by tie_break (best first)
        metadata: diagnostics including strict-stop fields
    """
    if K_eval <= 0:
        raise ValueError("K_eval must be positive")
    if K_cap <= 0:
        raise ValueError("K_cap must be positive")
    if stop_rule not in ("strict", "none"):
        raise ValueError("stop_rule must be 'strict' or 'none'")
    if not candidates_per_pos:
        return [((), 0.0)], ExactTopKMetadata(
            expansions=0,
            stop_reason="empty_input",
            uniqK=1,
            f_min_history=[],
            cost_K_history=[],
            final_fmin=None,
            final_costK_eval=None,
        )

    n_pos = len(candidates_per_pos)
    for pos, cands in enumerate(candidates_per_pos):
        if not cands:
            raise ValueError(f"Empty candidate list at position {pos}")

    # Heap item ordering includes a deterministic tie-break via prefix lex.
    # (Correctness depends only on cost; tie-break is for determinism.)
    heap: List[Tuple[float, int, str, Optional[str], Optional[str], Tuple[str, ...]]] = []
    heapq.heappush(heap, (0.0, 0, "", None, None, ()))

    expansions = 0

    # Unique-string tracking (string == join(words) here).
    # We keep best (lowest) cost per unique output string.
    C_str: Dict[str, Tuple[float, Tuple[str, ...]]] = {}
    cost_K_eval: Optional[float] = None
    final_fmin: Optional[float] = None
    final_costK_eval: Optional[float] = None
    stop_reason: Optional[str] = None

    f_min_history: List[float] = []
    cost_K_history: List[float] = []

    def recompute_cost_K_eval() -> float:
        items = list(C_str.items())
        items.sort(key=lambda kv: _tie_key(kv[1][0], kv[1][1], tie_break))
        return items[K_eval - 1][1][0]

    def prune_heap_by_threshold(threshold: float) -> None:
        # Safe because remaining edge costs are non-negative.
        # Any partial state with cost_sofar > threshold cannot yield a completion <= threshold.
        nonlocal heap
        if not heap:
            return
        heap = [item for item in heap if item[0] <= threshold]
        heapq.heapify(heap)

    while heap and len(C_str) < K_cap:
        expansions += 1
        if max_expansions is not None and expansions > max_expansions:
            stop_reason = "hit_expansion_limit"
            break

        cost_sofar, pos, prefix_lex, prev2, prev1, seq = heapq.heappop(heap)

        if pos == n_pos:
            out_str = " ".join(seq)
            old = C_str.get(out_str)
            if old is None or cost_sofar < old[0]:
                C_str[out_str] = (cost_sofar, seq)

                if len(C_str) == K_eval:
                    cost_K_eval = recompute_cost_K_eval()
                elif len(C_str) > K_eval and cost_K_eval is not None and cost_sofar <= cost_K_eval:
                    cost_K_eval = recompute_cost_K_eval()

                if cost_K_eval is not None:
                    prune_heap_by_threshold(cost_K_eval)

            if stop_rule == "strict" and cost_K_eval is not None and len(C_str) >= K_eval:
                if heap:
                    f_min = heap[0][0]
                    if (len(f_min_history) % 10) == 0 or len(C_str) == K_eval:
                        f_min_history.append(f_min)
                        cost_K_history.append(cost_K_eval)
                    if f_min > cost_K_eval:
                        stop_reason = "strict_fmin_gt_costK_eval"
                        final_fmin = f_min
                        final_costK_eval = cost_K_eval
                        break
                else:
                    stop_reason = "heap_empty_after_K_eval"
                    final_costK_eval = cost_K_eval
                    break
            continue

        cands = candidates_per_pos[pos]
        for w in cands:
            edge_cost = edge_cost_fn(prev2, prev1, w, pos)
            if edge_cost < 0:
                raise ValueError(
                    f"edge_cost must be non-negative (pos={pos}, word={w}, edge_cost={edge_cost})"
                )
            new_cost = cost_sofar + edge_cost
            new_seq = seq + (w,)
            new_prefix_lex = prefix_lex + (" " if prefix_lex else "") + w
            heapq.heappush(heap, (new_cost, pos + 1, new_prefix_lex, prev1, w, new_seq))

    if stop_reason is None:
        if len(C_str) >= K_cap:
            stop_reason = "hit_K_cap"
        elif not heap:
            stop_reason = "heap_empty"
        else:
            stop_reason = "unknown"

    seqs_with_cost: List[Tuple[Tuple[str, ...], float]] = []
    for cost, seq in C_str.values():
        seqs_with_cost.append((seq, cost))
    seqs_with_cost.sort(key=lambda sc: _tie_key(sc[1], sc[0], tie_break))

    return seqs_with_cost, ExactTopKMetadata(
        expansions=expansions,
        stop_reason=stop_reason,
        uniqK=len(C_str),
        f_min_history=f_min_history,
        cost_K_history=cost_K_history,
        final_fmin=final_fmin,
        final_costK_eval=final_costK_eval,
    )
