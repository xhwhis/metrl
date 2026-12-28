"""Pure CPU cost-aware DP wave planner for SPMD Megatron workers."""

from collections.abc import Sequence

from metrl.engines.megatron.model import LoadedBase
from metrl.engines.megatron.packs import pack_indices_ffd
from metrl.engines.megatron.recompute import cfg_int


def quad_cost_coeff(base: LoadedBase) -> float:
    """Estimates the quadratic attention-to-linear FLOP ratio per token from
    model config so LPT balances long attention-heavy documents against shorter
    packs without dataset-specific tuning."""
    cfg = base.spec.text_config
    hidden = cfg_int(cfg, "hidden_size", 2048, min_value=1)
    num_layers = cfg_int(cfg, "num_hidden_layers", 1, min_value=1)
    num_exp = cfg_int(cfg, "num_experts_per_tok", 0, min_value=1)
    moe_inter = cfg_int(cfg, "moe_intermediate_size", 0, min_value=1)
    shared_inter = cfg_int(cfg, "shared_expert_intermediate_size", 0, min_value=1)
    dense_inter = cfg_int(cfg, "intermediate_size", 4 * hidden, min_value=1)
    inter_eff = num_exp * moe_inter + shared_inter if num_exp > 0 and moe_inter > 0 else dense_inter
    linear_flops = max(1.0, 6.0 * (4.0 * hidden * hidden + 3.0 * hidden * inter_eff))

    full_attn_layers = sum(1 for info in base.wrappers.values() if info.leaf == "linear_qkv")
    full_attn_frac = min(1.0, full_attn_layers / num_layers) if full_attn_layers > 0 else 0.0
    attn_quad = 4.0 * base.num_attention_heads * base.head_dim * full_attn_frac
    return attn_quad / linear_flops


def plan_dp_waves(
    lengths: Sequence[int],
    world_size: int,
    pack_budget: int,
    quad_coeff: float,
    *,
    replay_flags: Sequence[bool] | None = None,
) -> list[list[list[int]]]:
    """Assigns example indices across `world_size` DP ranks via cost-aware LPT,
    packs each rank's examples under `pack_budget` with FFD (keeping routing
    replay and plain datums in separate packs), and aligns ranks into
    descending-cost waves (padding trailing empty waves with `[]`)."""
    if not lengths:
        return [[] for _ in range(world_size)]

    def item_cost(length: int) -> float:
        return float(length) * (1.0 + quad_coeff * float(length))

    indexed = sorted(
        enumerate(lengths),
        key=lambda pair: (item_cost(pair[1]), -pair[0]),
        reverse=True,
    )
    rank_items: list[list[tuple[int, int]]] = [[] for _ in range(world_size)]
    rank_loads: list[float] = [0.0] * world_size
    for idx, length in indexed:
        best = min(range(world_size), key=lambda r: (rank_loads[r], len(rank_items[r]), r))
        rank_items[best].append((idx, length))
        rank_loads[best] += item_cost(length)

    rank_packs: list[list[list[int]]] = []
    for items in rank_items:
        if replay_flags is not None:
            replay_group = [pair for pair in items if replay_flags[pair[0]]]
            plain_group = [pair for pair in items if not replay_flags[pair[0]]]
            packs = (pack_indices_ffd(replay_group, pack_budget) if replay_group else []) + (
                pack_indices_ffd(plain_group, pack_budget) if plain_group else []
            )
        else:
            packs = pack_indices_ffd(items, pack_budget)
        # Align heaviest packs into earlier waves so lockstep per-layer AllGather
        # pairs similar pack durations across ranks.
        packs.sort(key=lambda pack: sum(item_cost(lengths[i]) for i in pack), reverse=True)
        rank_packs.append(packs)

    num_waves = max((len(packs) for packs in rank_packs), default=0)
    for packs in rank_packs:
        while len(packs) < num_waves:
            packs.append([])
    return rank_packs
