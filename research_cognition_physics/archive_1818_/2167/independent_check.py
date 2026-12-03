"""Angular decomposition and sign-sensitive integrals from the printed papers."""
import argparse
import hashlib
import json
from math import comb, erf, erfc, exp, fsum, pi, sqrt
from pathlib import Path

# (amplitude, standard deviation, centre), fm scale. Eq. 12 and Table I.
CURVES = {
    "mDG": [(-0.1498, 1.192, 2.6192), (0.3462, 1.3793, 0.466405)],
    "mTG": [(3.514009, 1.9457, 0.0029), (4.53567, 1.3809, 0.8595),
            (-1.5007, 1.14085, 1.513)],
}
RMAX = 40.0


def coupled_state(high, mu):
    # K=1 and one spin 1/2. mu is the total magnetic projection.
    up = sqrt((1.5 + mu) / 3)
    down = sqrt((1.5 - mu) / 3)
    coeff = (up, down) if high else (-down, up)
    return {(mu - spin, spin): value for spin, value in zip((0.5, -0.5), coeff)
            if value}


def magnetic(initial, final, q):
    total = 0.0
    for (rest, spin), value in initial.items():
        if q == 0:
            total += value * (2 * spin) * final.get((rest, spin), 0)
        elif spin + q in (-0.5, 0.5):
            total += value * (-q * sqrt(2)) * final.get((rest, spin + q), 0)
    return total


def reduced_spin():
    total_norm_sq = fsum(
        magnetic(coupled_state(True, mi), coupled_state(False, mf), q) ** 2
        for mi in (-1.5, -0.5, 0.5, 1.5) for mf in (-0.5, 0.5)
        for q in (-1, 0, 1)
    )
    stretched = magnetic(coupled_state(True, 1.5), coupled_state(False, 0.5), -1)
    assert abs(total_norm_sq - 16/3) < 1e-13
    assert abs(stretched - sqrt(4/3)) < 1e-13
    return sqrt(total_norm_sq)


def gauss_power(power, low, high, width, center):
    u, v = (low - center) / width, (high - center) / width
    cu, cv = exp(-0.5 * u*u), exp(-0.5 * v*v)
    if u >= 0:
        mass = erfc(u / sqrt(2)) - erfc(v / sqrt(2))
    elif v <= 0:
        mass = erfc(-v / sqrt(2)) - erfc(-u / sqrt(2))
    else:
        mass = erf(v / sqrt(2)) - erf(u / sqrt(2))
    moments = [sqrt(pi / 2) * mass, cu - cv]
    for k in range(2, power + 1):
        moments.append(u**(k-1)*cu - v**(k-1)*cv + (k-1)*moments[k-2])
    return width * fsum(comb(power, k) * center**(power-k) * width**k * moments[k]
                        for k in range(power+1))


def integral(curve, low, high, extra_power=0):
    return 4*pi*fsum(a * gauss_power(3+j+extra_power, low, high, w, c)
                     for j, (a, w, c) in enumerate(curve))


def density(curve, r):
    return fsum(a*r**k * exp(-0.5*((r-c)/w)**2) for k, (a,w,c) in enumerate(curve, 1))


def crossings(curve):
    # Cross-check only. The decisive fixed bounded ramp uses no node finder.
    roots = []
    lo = 1e-6
    for j in range(1, 4001):
        hi = j/100
        if density(curve, lo) * density(curve, hi) < 0:
            left, right = lo, hi
            for _ in range(50):
                mid = (left + right)/2
                if density(curve, left)*density(curve, mid) <= 0:
                    right = mid
                else:
                    left = mid
            roots.append((left + right)/2)
        lo = hi
    return roots


def ramp(curve, radius, half_width):
    lo, hi = radius-half_width, radius+half_width
    return (integral(curve, 0, lo) - integral(curve, hi, RMAX)
            + (radius * integral(curve, lo, hi) - integral(curve, lo, hi, 1)) / half_width)


def curve_checks(curve, bound):
    nodes = [0] + crossings(curve) + [RMAX]
    tv = fsum(abs(integral(curve, a, b)) for a, b in zip(nodes, nodes[1:]))
    moment = fsum(abs(integral(curve, a, b, 1)) for a, b in zip(nodes, nodes[1:]))
    # For r>=40, r-c>=0.93*r and w<2. Thus each Gaussian <= exp(-r^2/10).
    # Further exp(-r^2/10) <= exp(-4*r); overbound r^(3...6) by r^6.
    tail = 4*pi*sum(abs(a) for a,_,_ in curve)*exp(-4*RMAX)*fsum(
        comb(6,j)*RMAX**(6-j)*factorial(j)/4**(j+1) for j in range(7))
    assert tail < 1e-57
    test = ramp(curve, 3.5, 0.3)
    assert test > bound
    return {"nodes_fm_before_40": [round(x,6) for x in nodes[1:-1]],
            "tv": round(tv, 7), "excess_tv":round(tv-bound,7),
            "min_relative_extra_tv":round(1-bound/tv,7),
            "signed_integral": round(integral(curve,0,RMAX),7),
            "abs_first_moment_fm":round(moment,6),
            "necessary_Ge_point_proton_rms_fm":round(moment/bound,6),
            "ramp3p5_halfwidth0p3":round(test,7),
            "ramp3p5_halfwidth1p0":round(ramp(curve,3.5,1),7),
            "all_tail_moments_order0_or1_less_than": "1e-57"}


from math import factorial


def compute():
    coeff = reduced_spin()
    bound = coeff*sqrt(40*32)
    return {
        "reduced_sigma_for_common_K1": round(coeff,10),
        "qminus1_stretched_CG_div_sqrt_2_abs": 0.5,
        "bare_all_nucleons_bound":round(bound,9),
        "bare_inert_Ni56_valence_bound":round(coeff*sqrt(12*4),9),
        "PRL_table_I": {key:curve_checks(curve, bound) for key,curve in CURVES.items()},
        "Ge71_charge_radius_Wang_table1_fm":[4.032,0.002,0.005],
        "CONUS_M_to_K_observed":[0.0214,0.0004],
        "published_factorized_LO_and_mDG_M_over_K":[0.0214,0.0213],
        "M_over_K_model_difference_in_units_exp_error":round((.0214-.0213)/.0004,4),
    }


if __name__ == "__main__":
    opts = argparse.ArgumentParser()
    opts.add_argument("--check", action="store_true")
    args = opts.parse_args()
    out = Path(__file__).with_name("independent_results.json")
    payload = json.dumps(compute(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if out.read_bytes() != payload.encode():
            raise SystemExit("independent results differ")
    else:
        out.write_bytes(payload.encode())
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
