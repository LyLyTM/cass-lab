"""Print the exact-arithmetic tables behind the README findings."""
from fractions import Fraction as F

import cass_lab as c


def pct(fr):
    return f"{float(fr):.2f}%"


print("== 1. Speedup range vs full-depth AR (RTX 4090) ==")
for s in c.SPEEDUP_4090:
    print(f"  {float(s):.2f}x  remaining {c.remaining_time(s)} "
          f"({pct(c.remaining_time(s) * 100)})  saved {pct(c.time_saved_pct(s))}")
print(f"  range width {c.range_width_ratio(c.SPEEDUP_4090)} "
      f"~ {float(c.range_width_ratio(c.SPEEDUP_4090)):.3f}x")

print("== 2. Margin over fastest competitor (10 panels) ==")
for m in c.MARGIN_OVER_FASTEST:
    print(f"  +{float(m):.1f}% throughput = {pct(c.margin_as_time_saved_pct(m))} "
          f"wall time saved")
lo, hi = c.competitor_speedup_bounds()
print(f"  competitor speedup vs AR only bounded: {float(lo):.3f}x..{float(hi):.3f}x")
print(f"  margin width ratio {c.range_width_ratio(c.MARGIN_OVER_FASTEST)} "
      f"~ {float(c.range_width_ratio(c.MARGIN_OVER_FASTEST)):.2f}x; "
      f"sign-test toy p = {c.sign_test_toy(c.PANELS)}")

print("== 3. Recurrent compute cut vs maximum-width ==")
for cut in c.RECURRENT_CUT:
    print(f"  -{float(cut):.1f}%  remaining {float(c.recurrent_remaining_pct(cut)):.1f}%  "
          f"compute-bound ceiling {float(c.compute_bound_throughput_ceiling(cut)):.3f}x")

print("== 4. RTX A6000 Main Suite ==")
print(f"  {float(c.SPEEDUP_A6000):.2f}x remaining {c.remaining_time(c.SPEEDUP_A6000)} "
      f"({pct(c.remaining_time(c.SPEEDUP_A6000) * 100)}); "
      f"{c.a6000_over_4090_max()} ~ {float(c.a6000_over_4090_max()):.3f}x the 4090 max")

print("== 5. Denominators ==")
print(f"  {c.PANELS} panels / {c.CHECKPOINTS} checkpoints = "
      f"{F(c.PANELS, c.CHECKPOINTS)} panels each on average; "
      f"{c.MODEL_GPU_SETTINGS} model-GPU settings < {c.CHECKPOINTS} x 2 GPUs")

print("== 6. Toy causal-closure ranking flip ==")
for name in "ABC":
    print(f"  {name}: naive {float(c.naive_efficiency(name)):.3f}  "
          f"closure bundle {c.bundle_efficiency(name)} "
          f"~ {float(c.bundle_efficiency(name)):.3f}")
