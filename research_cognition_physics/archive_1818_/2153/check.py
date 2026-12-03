"""Two uses of one cubic vertex. Run directly to regenerate, or --check to verify."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def angular_parameter(x, a):
    return 4*x*(x+a-1)/(a+2*x)**2


def angular_primitive(z, rho, contact):
    y = math.sqrt(rho)
    linear = math.atanh(y*z)/y
    return z/(2*(1-rho*z*z)) + linear/2 - 2*contact*linear + contact**2*z


def bin_bounds(edges, rho, contact, competing, n, scale):
    # Rational lower and upper rectangles, with outward rounding before adding.
    left, right = map(F, edges)
    step = (right-left)/n
    lower = upper = 0
    for i in range(n):
        z1, z2 = left+i*step, left+(i+1)*step
        a_lo = 1/(1-rho[0]*z1**2)
        a_hi = 1/(1-rho[1]*z2**2)
        if competing:
            a_lo, a_hi = contact[0]-a_hi, contact[1]-a_lo
        assert 0 < a_lo <= a_hi
        lower += math.floor(a_lo**2*scale)
        upper += math.ceil(a_hi**2*scale)
    return lower*step/scale, upper*step/scale


def digits(x):
    return round(float(x), 9)


def compute():
    cfg = read("inputs.json")
    mass = list(map(lambda value: F(str(value)), read(cfg["light_mass_path"])["mass_light"]))
    # Pool both candidate mass curves and all p in the registered interval.
    a_lo, a_hi = F(4), 1+3/mass[0]**2
    x_lo, x_hi = [F(q)**2 for q in cfg["p_over_m"]]
    rho = [angular_parameter(x_lo, a_hi), angular_parameter(x_hi, a_lo)]
    ct = [2+4*x_lo/a_hi, 2+4*x_hi/a_lo]
    central_m = float(sum(mass)/2)
    central = {}
    bands = {}
    for kind in ["pure", "contact"]:
        competing = kind == "contact"
        inner, outer = [bin_bounds(edges, rho, ct, competing, cfg["subintervals"],
                                   cfg["integrand_round_scale"])
                        for edges in cfg["absolute_cos_theta_bins"]]
        ratio = [outer[0]/inner[1], outer[1]/inner[0]]
        bands[kind] = [math.floor(ratio[0]*10**6)/10**6, math.ceil(ratio[1]*10**6)/10**6]
        central[kind] = {}
        for name, a in [("factor",4.),("added",1+3/central_m**2)]:
            r = angular_parameter(1., a)
            c = (2+4/a) if competing else 0.
            def integral(edges):
                z1, z2 = map(float, edges)
                return angular_primitive(z2,r,c)-angular_primitive(z1,r,c)
            lower, higher = map(integral, cfg["absolute_cos_theta_bins"])
            central[kind][name] = digits(higher/lower)
            assert ratio[0] < higher/lower < ratio[1]
    angular_error = float(cfg["angular_ratio_total_error"])
    assert bands["pure"][0]-bands["contact"][1] > 2*angular_error

    mlo, mhi = map(float, mass)
    pmax = float(cfg["slow_incoming_p_max"])
    cut = float(cfg["hard_momentum_cut"])
    err = float(cfg["hard_momentum_total_error"])
    max_factor = math.sqrt(3*mhi**2+pmax**2)
    min_added = math.sqrt(3)
    assert max_factor+err < cut < min_added-err

    m = central_m
    M = math.sqrt(m*m+3)
    soft = math.sqrt(M*M/4-m*m)
    hard = math.sqrt(3)
    width = soft/(16*math.pi*M**2)
    coeff = hard/(16*math.pi*M**7)
    assert math.isclose(coeff/width**2, 16*math.pi*hard/(M**3*soft**2))
    # Columns count H, both signed soft L modes, both signed hard L modes.
    states = [(2,0,0),(1,2,0),(0,4,0),(0,0,2)]
    energies = [M*h+math.hypot(m,soft)*s+math.hypot(m,hard)*b for h,s,b in states]
    assert all(abs(e-2*M) < 1e-12 for e in energies)
    assert all(2*h+s+2*b==4 and s%2==0 and b%2==0 for h,s,b in states)
    den = 4
    TH = m/den
    muL,muH = TH*math.log(2),2*TH*math.log(2)
    assert 0 < muL < m and muH < M
    def occupation(e,mu):
        return 1/math.expm1((e-mu)/TH)
    nH = occupation(M,muH)
    ns = occupation(M/2,muL)
    nh = occupation(M,muL)
    r1 = nH*(1+ns)**2/((1+nH)*ns**2)
    r2 = nH**2*(1+nh)**2/((1+nH)**2*nh**2)
    assert math.isclose(r1,1) and math.isclose(r2,4)
    return {"mass_light":list(map(float,mass)), "central_added_branch":
            {"M":digits(M),"q_soft":digits(soft),"q_hard_at_rest":digits(hard),
             "decay_width_over_kappa_squared":digits(width),
             "threshold_sigma_v_over_kappa_fourth":digits(coeff),
             "threshold_sigma_v_over_decay_width_squared":digits(coeff/width**2),
             "angular_test_pair_energy_at_p_m":digits(2*math.hypot(M,m))},
            "angular_outer_over_inner":{"central_at_p_over_m_one":central,
             "outward_bounds_both_models_and_registered_momenta":bands,
             "per_hypothesis_total_ratio_error_budget":angular_error},
            "hard_line_slow_beams":{"factor_true_upper":digits(max_factor),
             "added_true_lower":digits(min_added),"cut":cut,"total_error_per_line":err},
            "rectangular_box_added_center":{"period_x_over_2pi":digits(cfg["box_soft_x_harmonic"]/soft),
             "period_y_over_2pi":digits(cfg["box_hard_y_harmonic"]/hard),
             "on_shell_subset_counts_H_softL_hardL":states,
             "total_energy":digits(2*M),"fugacity_weight_exponent_all_states":2},
            "chemical_count_forward_over_reverse":{"one_parent":digits(r1),
             "two_parent":digits(r2),"stoichiometric_integer_index":abs((-1)*2-(-2)*2)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(compute(), ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    target = ROOT/"results.json"
    if args.check:
        if target.read_bytes().replace(b"\r\n", b"\n") != raw:
            raise SystemExit("Stored results differ")
    else:
        target.write_bytes(raw)
    print("2153 PASS", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
