"""Kinematic reach of a single real decay and a two-parent elastic angular test."""
import argparse
import hashlib
import json
from decimal import Decimal as D, getcontext
from pathlib import Path


getcontext().prec = 64
HERE = Path(__file__).resolve().parent
BINS = [(D("0"), D(".2")), (D(".6"), D(".72")), (D(".9"), D("1"))]
TERMS = 100
PAD = D("1e-48")


def even_moment(left, right, j):
    order = 2 * j + 1
    return (right ** order - left ** order) / ((right - left) * order)


POWERS = [[even_moment(left, right, j) for j in range(1, TERMS + 1)]
          for left, right in BINS]


def angular(mass, p):
    rho = 2 * p * p / (mass * mass + 2 * p * p)
    q = rho * rho
    assert q <= D(".250000000000000000001")
    first, second = [], []
    for moments in POWERS:
        # Horner form, for <X-1> and <(X-1)^2>. Both series have positive terms.
        mean = square = D(0)
        for j in range(TERMS, 0, -1):
            mean = q * (mean + moments[j-1])
            square = q * (square + (j-1) * moments[j-1])
        first.append(mean)
        second.append(square)
    weight = (first[2] - first[1]) / (first[2] - first[0])
    contrast = weight * second[0] + (1-weight) * second[2] - second[1]
    gain = 2 * mass * mass / (mass * mass + 2 * p * p)
    # Independent check from the primitives of X and X^2.
    exact = []
    for left, right in BINS:
        def primitives(z):
            a = ((1 + rho*z) / (1-rho*z)).ln() / (2*rho)
            return a, (a + z/(1-q*z*z))/2
        a, b = primitives(left), primitives(right)
        exact.append([(b[i]-a[i])/(right-left) for i in range(2)])
    for i, (ex, ex2) in enumerate(exact):
        assert abs(ex-1-first[i]) < PAD
        assert abs(ex2-2*ex+1-second[i]) < PAD
    return first, second, weight, contrast, gain, rho


def certified_band(mass, lower, upper):
    # Bracket all moments on each closed interval; no monotonicity assumption on D.
    cuts = [lower + (upper-lower)*i/32 for i in range(33)]
    vals = [angular(mass, p) for p in cuts]
    bounds = []
    for previous, current in zip(vals, vals[1:]):
        low_u, low_v, _, _, high_g, _ = previous
        high_u, high_v, _, _, low_g, _ = current
        wl = (low_u[2]-high_u[1]-2*PAD)/(high_u[2]-low_u[0]+2*PAD)
        wh = (high_u[2]-low_u[1]+2*PAD)/(low_u[2]-high_u[0]-2*PAD)
        assert 0 < wl <= wh < 1
        low_d = wl*low_v[0] + (1-wh)*low_v[2] - high_v[1] - 4*PAD
        high_d = wh*high_v[0] + (1-wl)*high_v[2] - low_v[1] + 4*PAD
        bounds.append((low_d*low_g**2-PAD, high_d*high_g**2+PAD))
    return min(x for x, _ in bounds), max(y for _, y in bounds)


def number(x):
    return float(format(x, ".13g"))


def compute():
    light = 1 / D("1.00811342523")
    heavy = (light*light+3).sqrt()
    rest_energy = heavy/2
    soft = (rest_energy**2-light**2).sqrt()
    source = json.loads((HERE.parent/"2151"/"results.json").read_text(encoding="utf-8"))
    assert abs(soft-D(str(source["central_add_momentum"]))) < D("1e-12")
    assert abs(heavy-D(str(source["central_add_mass"]))) < D("1e-12")
    hard = heavy/D(2).sqrt()
    hard_energy = (light**2+hard**2).sqrt()
    ys = angular(heavy,soft)
    yh = angular(heavy,hard)
    gamma = (hard_energy*rest_energy-hard*soft)/light**2
    sh = (hard*rest_energy-hard_energy*soft)/light**2
    assert abs(gamma**2-sh**2-1) < PAD
    cosine = D(".99")
    pmin = sh*rest_energy + gamma*soft*cosine
    assert abs(sh*rest_energy+gamma*soft-hard) < PAD
    band = certified_band(heavy,pmin,hard)
    main_inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    tol = D(str(main_inputs["absolute_ratio_error"]))
    width_for_main = hard*(1-(1-tol).sqrt())/(gamma*soft)
    # Blind spectator reconstruction (common lab). Test non-collinear samples.
    for u1, u2, cos_phi in [(cosine, cosine, D(1)),
                             (cosine, D(".996"), D("-.4")), (D(1),D(1),D(0))]:
        e1,e2 = [gamma*rest_energy+sh*soft*u for u in (u1,u2)]
        l1,l2 = [sh*rest_energy+gamma*soft*u for u in (u1,u2)]
        cross = soft**2*((1-u1*u1)*(1-u2*u2)).sqrt()*cos_phi
        inv = 2*light**2+2*(e1*e2+l1*l2-cross)
        p = (inv/4-light**2).sqrt()
        assert pmin-PAD <= p <= hard+PAD
    return {
        "normalization": "hbar=c=1. I=32 pi s d(sigma)/d|cos(theta)|. Q in g^2.",
        "masses": {"m": number(light), "M": number(heavy)},
        "same_parent": {
            "p_star": number(soft), "sqrt_s": number(heavy),
            "rho": number(ys[5]), "weight_first_bin": number(ys[2]),
            "D_for_unit_X": number(ys[3]), "G_over_g": number(ys[4]),
            "collimated_contrast_over_g_squared": number(ys[3]*ys[4]**2),
            "ratio_to_hard_contrast": number(ys[3]*ys[4]**2/yh[3]),
            "unresolved_s_wave_contrast_about_fixed_axis": 0},
        "independent_parents": {
            "p_target":number(hard), "target_sqrt_s":number(2*hard_energy),
            "rho":number(yh[5]), "weight_first_bin":number(yh[2]),
            "contrast_over_g_squared_at_target":number(yh[3]),
            "minimum_symmetric_parent_rapidity":number((gamma+sh).ln()),
            "gamma":number(gamma), "two_parent_kinetic_cost":number(2*heavy*(gamma-1)),
            "one_daughter_forward_cone_cosine":number(cosine),
            "two_cones_fraction_given_two_isotropic_LL_decays":number((1-cosine)**2),
            "sharp_p_CM_interval":[number(pmin),number(hard)],
            "relative_width":number(1-pmin/hard),
            "largest_angular_width_1_minus_cosine_for_main_ratio_tolerance":number(width_for_main),
            "two_cone_fraction_at_main_ratio_tolerance":number(width_for_main**2),
            "rounded_outward_Q_over_g_squared_for_all_cone_pairs":[0.0200,0.0203],
            "computed_conservative_bounds":[number(x) for x in band]}
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    bounds = result["independent_parents"]["computed_conservative_bounds"]
    assert 0.0200 < bounds[0] <= bounds[1] < 0.0203
    data = json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != data:
            raise SystemExit("independent results differ")
    else:
        target.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
