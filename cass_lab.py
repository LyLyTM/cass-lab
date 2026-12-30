"""Exact-arithmetic audit of the CASS abstract (arXiv:2612.46493).

Only the official abstract was read; no looped model or GPU run is
reproduced. Every number below is taken verbatim from that abstract and
combined with fractions.Fraction so each implication is exact.
"""
from fractions import Fraction as F

# --- Headline numbers, verbatim from the abstract ---
SPEEDUP_4090 = (F(264, 100), F(648, 100))     # 2.64x-6.48x vs full-depth AR, RTX 4090
CHECKPOINTS = 5                                # five checkpoints
FAMILIES = 2                                   # two looped model families
MARGIN_OVER_FASTEST = (F(48, 10), F(181, 10))  # +4.8%..+18.1% vs fastest competitor
PANELS = 10                                    # ten evaluation panels, all won
RECURRENT_CUT = (F(379, 10), F(409, 10))       # -37.9%..-40.9% vs maximum-width
MODEL_GPU_SETTINGS = 4                         # four model-GPU settings, all faster
SPEEDUP_A6000 = F(715, 100)                    # 7.15x vs AR, Main Suite, RTX A6000


def remaining_time(speedup):
    """Fraction of baseline wall time left at a given speedup."""
    return F(1, 1) / speedup


def time_saved_pct(speedup):
    return (1 - remaining_time(speedup)) * 100


def range_width_ratio(pair):
    return pair[1] / pair[0]


def competitor_speedup_bounds():
    """Cross-paired extremes: CASS speedup / (1 + margin) over both ranges.

    The abstract does not pair a margin with a speedup, so the fastest
    competitor's own speedup over AR is only bounded, not known.
    """
    lo = SPEEDUP_4090[0] / (1 + MARGIN_OVER_FASTEST[1] / 100)
    hi = SPEEDUP_4090[1] / (1 + MARGIN_OVER_FASTEST[0] / 100)
    return lo, hi


def margin_as_time_saved_pct(margin_pct):
    """A +m% throughput margin is only m/(100+m) of wall time saved."""
    return margin_pct / (100 + margin_pct) * 100


def recurrent_remaining_pct(cut_pct):
    return 100 - cut_pct


def compute_bound_throughput_ceiling(cut_pct):
    """Toy ceiling if recurrent compute were the whole cost (it is not)."""
    return F(100, 1) / (100 - cut_pct)


def sign_test_toy(wins):
    """P(all wins) under a fair coin; panels sharing checkpoints break this."""
    return F(1, 2 ** wins)


def a6000_over_4090_max():
    return SPEEDUP_A6000 / SPEEDUP_4090[1]


# --- Toy causal-closure scheduling demo ---
# Each candidate: (terminal probability mass, own marginal latency,
# ancestor ids that must also be scheduled). Under causal closure a
# candidate's true price includes its unscheduled ancestors, which can
# flip the benefit-per-latency ranking the abstract's surrogate uses.
TOY_CANDIDATES = {
    "A": (F(30, 100), F(1), ()),
    "B": (F(45, 100), F(1), ("B1", "B2")),
    "B1": (F(2, 100), F(1), ()),
    "B2": (F(2, 100), F(1), ()),
    "C": (F(25, 100), F(1), ("C1",)),
    "C1": (F(20, 100), F(1), ()),
}


def closure_bundle(name, scheduled=frozenset()):
    """Nodes that must run to schedule `name`, minus already scheduled."""
    mass, _, ancestors = TOY_CANDIDATES[name]
    bundle = {name}
    for anc in ancestors:
        bundle |= closure_bundle(anc, scheduled)
    return bundle - set(scheduled)


def bundle_efficiency(name, scheduled=frozenset()):
    """Terminal mass per unit latency of the whole causal bundle."""
    bundle = closure_bundle(name, scheduled)
    mass = sum(TOY_CANDIDATES[n][0] for n in bundle)
    latency = sum(TOY_CANDIDATES[n][1] for n in bundle)
    return mass / latency


def naive_efficiency(name):
    """Mass per unit latency ignoring ancestors (the trap)."""
    mass, latency, _ = TOY_CANDIDATES[name]
    return mass / latency
