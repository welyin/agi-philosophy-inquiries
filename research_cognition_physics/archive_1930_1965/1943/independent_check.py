"""External and internal cross-checks of spatially compensated birth energy."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path


def origin(label):
    if label == "A_outer":
        return [(F(1), 3), (F(1, 3), -3)]
    if label == "A_inner":
        return [(F(1), 3), (F(5, 3), -3)]
    if label == "B":
        return [(F(1, 2), 1), (F(1, 4), -1)]
    raise ValueError(label)


def interaction(left, right, halfwidth):
    # t=R/r; disjoint uniform t intervals except for identical centers.
    ans = F(0)
    for ta, da in left:
        for tb, db in right:
            assert ta == tb or abs(ta-tb) >= 2*halfwidth
            mean = min(ta, tb) - (halfwidth/3 if ta == tb else 0)
            ans += da*db*mean
    return ans


def integrated(left, right, w):
    # Second evaluation: integrate product of piecewise linear cumulative sources.
    cuts = sorted({x+d*w for profile in (left, right) for x, _ in profile for d in (-1, 1)} | {F(0)})
    def cumulative(profile, t):
        return sum(v*max(F(0), min(F(1), (x+w-t)/(2*w))) for x, v in profile)
    ans = F(0)
    for a, b in zip(cuts, cuts[1:]):
        l0, l1 = cumulative(left, a), cumulative(left, b)
        r0, r1 = cumulative(right, a), cumulative(right, b)
        ans += (b-a)*(2*l0*r0+l0*r1+l1*r0+2*l1*r1)/6
    return ans


def potential(source, test_t, w):
    assert all(abs(test_t-t) >= w or w == 0 for t, _ in source)
    return sum(energy * min(t, test_t) for t, energy in source)


def report():
    b = origin("B")
    output = {}
    for width in (F(0), F(1, 100)):
        cases = {}
        for name in ("A_outer", "A_inner"):
            a = origin(name)
            assert sum(delta for _,delta in a) == sum(delta for _,delta in b) == 0
            aa, ab, bb = [interaction(x, y, width) for x, y in ((a,a),(a,b),(b,b))]
            if width:
                assert all(interaction(x,y,width) == integrated(x,y,width)
                           for x,y in ((a,a),(a,b),(b,b)))
            assert all(potential(a, loc, width) == potential(b, loc, width) == 0
                       for loc in (F(1, 6), F(1, 7), F(1, 200)))
            clock = potential(a, F(1,2), width) - potential(a, F(1,6), width)
            assert clock == ab
            cases[name] = {"AA_AB_BB": [str(q) for q in (aa,ab,bb)],
                           "determinant": str(aa*bb-ab*ab),
                           "A_inner_clock_minus_outer_in_attraction_units": str(clock)}
        output[str(width)] = cases
    tolerance = F(1,20)
    lo = 3*(1/(2+tolerance)-1/(3-tolerance))
    hi = 3*(1/(2-tolerance)-1/(3+tolerance))
    h, c, g, freq = 6.62607015e-34, 299792458, 6.67430e-11, 12.6e6
    mass = h*freq/c**2
    return {"energy_profiles_in_inverse_radius": {
                k:[[str(x),v] for x,v in origin(k)] for k in ("A_outer", "A_inner", "B")},
            "thin_and_finite_shells_in_halfwidth_R_over_r": output,
            "signed_outer_AB_if_all_radii_accurate_to_0p05R": [float(lo), float(hi)],
            "max_common_absolute_error_for_separated_readouts_strict": float(lo/2),
            "illustration_1m_12p6MHz": {
                "one_cell_mass_kg": mass, "abs_fractional_clock_shift": g*mass/(2*c**2),
                "abs_AB_energy_J": g*mass**2/2, "abs_AB_Hz": g*mass**2/(2*h)}}


def printable(v):
    if isinstance(v, dict):
        return {k: printable(x) for k, x in v.items()}
    if isinstance(v, list):
        return [printable(x) for x in v]
    return float(f"{v:.12g}") if isinstance(v, float) else v


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    data = (json.dumps(printable(report()), indent=2, sort_keys=True) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.parse_args().check:
        if data != path.read_bytes():
            raise SystemExit("1943 shell check differs from archive")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
