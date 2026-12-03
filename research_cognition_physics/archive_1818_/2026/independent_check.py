"""Independent charm proper-time check of the common strong-phase mirror."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


def number(x):
    return float(f"{x:.12g}")


def interval(center, down, up, widths=2):
    return [number(center-widths*down), number(center+widths*up)]


def eigenmodes(t, x, y):
    first = cmath.exp(-0.5*t*(1+y+1j*x))
    second = cmath.exp(-0.5*t*(1-y-1j*x))
    return (first+second)/2, (first-second)/2


def charm_rate(t, x, y, a, abar, qop):
    gplus, gminus = eigenmodes(t, x, y)
    return abs(gplus*a + qop*gminus*abar)**2


def bin_rate(t, x, y, f, fbar, c, s):
    return math.exp(-t)*(
        (f+fbar)*math.cosh(y*t)/2 + (f-fbar)*math.cos(x*t)/2
        -math.sqrt(f*fbar)*c*math.sinh(y*t)
        +math.sqrt(f*fbar)*s*math.sin(x*t)
    )


def sine_response(z):
    return 4*math.sin(z/2)**2/z if z else 0.0


def check_exact_laws():
    a, abar, qop = .71-.32j, .29+.65j, .91+.12j
    checks = 0
    for x in (.0056, -.0043, .27):
        for y in (-.013, .03):
            for t in (0., .2, 1., 2., 3.3):
                for first, second, ratio in ((a, abar, qop), (abar, a, 1/qop)):
                    measured = charm_rate(t, x, y, first, second, ratio)
                    reflected = charm_rate(t, -x, y, first.conjugate(),
                                           second.conjugate(), ratio.conjugate())
                    assert abs(measured-reflected) < 2e-14
                    checks += 1
                gram = a.conjugate()*abar/(abs(a)*abs(abar))
                expected = bin_rate(t, x, y, abs(a)**2, abs(abar)**2,
                                    gram.real, gram.imag)
                assert abs(expected-charm_rate(t, x, y, a, abar, 1)) < 2e-14
    # Integrate the full two mirrored rates separately, including the width splitting.
    f, fbar, c, s = .067, .021, .001, -.893
    for x, y, width in ((.0056,.003,1.), (-.0056,.006,1.), (.27,.31,.67)):
        windows = []
        for start in (0., width):
            n = 400
            terms = []
            for j in range(n+1):
                t = start+width*j/n
                difference = (bin_rate(t,x,y,f,fbar,c,s)
                              -bin_rate(t,x,y,fbar,f,c,-s))
                weight = 1 if j in (0,n) else (4 if j%2 else 2)
                terms.append(weight*math.exp(t)*difference)
            windows.append(math.fsum(terms)/(3*n))
        weight = 2*math.cos(x*width)-1
        observed = (windows[1]-weight*windows[0])/(2*math.sqrt(f*fbar))
        assert abs(observed-s*sine_response(x*width)) < 3e-14
    return checks


def results():
    # Belle PRD 89 Table II and LHCb PRL 127, p.8, units 10^-3.
    b, l = 5.6, 3.97
    lower, upper, lc = (1.9,.9,.9), (1.9,.3,.6), (.46,.29)
    comparisons = {}
    for name, combine in (("quadrature",math.hypot),
                          ("individual_box",lambda *e: sum(e))):
        bd, bu, lw = combine(*lower), combine(*upper), combine(*lc)
        bwindow, lwindow = interval(b,bd,bu), interval(l,lw,lw)
        gap = bwindow[0]+lwindow[0]
        assert gap > 0 and max(bwindow[0],lwindow[0]) < min(bwindow[1],lwindow[1])
        comparisons[name] = {
            "belle": bwindow, "lhcb": lwindow,
            "reflected_lhcb": [-lwindow[1],-lwindow[0]],
            "gap_to_reflected": number(gap),
            "first_common_width_multiple_on_mirror": number((b+l)/(bd+lw))
        }
    # BESIII PRD 101 Tables V and VII, equal-phase bin +3.
    x0 = b*.001
    f, fbar, strong = .067, .021, -.893  # S=Im(A* Abar)/norm
    nominal = strong*sine_response(x0)
    xlo, xhi = [j*.001 for j in comparisons["quadrature"]["belle"]]
    slo = .893-2*math.hypot(.112,.020)
    fhi, fbarlo = f+2*.002, fbar-2*.001
    max_prompt = (fhi-fbarlo)/(2*math.sqrt(fhi*fbarlo))
    # M(x;r0)-M(x;r(x))=(r(x)-r0) U_E/(2 sqrt(F Fbar)).
    # |r(x)-r0|<=|x^2-x0^2| for T=1; 0<x<0.01 in this rectangle.
    setting_error = max(abs(t*t-x0*x0) for t in (xlo,xhi))*(max_prompt+1)
    margin = slo*sine_response(xlo)-setting_error
    assert 0 < xlo < xhi < .01 and margin > 0
    return {
        "round": 2026,
        "actual_charm_samples_two_width_x_times_1000":comparisons,
        "new_sample_two_window_observable": {
            "x_reference_belle":x0, "weight_on_early_window":number(2*math.cos(x0)-1),
            "BESIII_equal_bin":3, "F_plus3":f,"F_minus3":fbar,
            "S_our_convention":strong, "c3":.001,
            "T_lifetimes":1, "calibrated_central":number(nominal),
            "fixed_x_opposite_S":number(-nominal),
            "central_distance":number(2*abs(nominal)),
            "physical_min_abs_S_two_quadrature_widths":number(slo),
            "max_bias_from_fixed_nominal_weight_in_same_box":number(setting_error),
            "certified_min_abs_response_same_box":number(margin),
            "raw_weighted_difference_per_prompt_normalization":number(2*math.sqrt(f*fbar)*nominal)
        },
        "exact_conjugation_checks_two_flavors_including_CPV":check_exact_laws(),
        "full_rate_two_window_quadrature_checks":3
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    serialized = json.dumps(results(), ensure_ascii=False, indent=2, sort_keys=True)+"\n"
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_text(encoding="utf-8") != serialized:
            raise SystemExit("independent result mismatch")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
    print("2026 independent", hashlib.sha256(serialized.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()

