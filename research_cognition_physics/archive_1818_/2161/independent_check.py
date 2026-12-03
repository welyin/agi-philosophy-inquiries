"""Poh et al., PRA 75, 043816. Arithmetic on printed fits, no curve sampling."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
FITS = {"A": (.98, .12, 79., 1.6), "B": (.93, .06, 5., .8),
        "C": (.98, .05, -45., .6)}


def stokes(v, gamma):
    angle = math.radians(2 * gamma)
    return v * math.cos(angle), v * math.sin(angle)


def pass_rate(v, gamma, angle):
    return (1 + v * math.cos(math.radians(2 * (angle-gamma)))) / 2


def spinor(rz, rx, ry):
    u = math.sqrt((1 + rz)/2)
    return u, complex(rx, ry)/(2*u)


def real_linear_rate(spin, angle):
    a = math.radians(angle)
    return abs(math.cos(a)*spin[0] + math.sin(a)*spin[1])**2


def compute():
    va, _, ga, _ = FITS["A"]
    vb, _, gb, _ = FITS["B"]
    a, b = stokes(va, ga), stokes(vb, gb)
    diff = [x-y for x, y in zip(a, b)]
    angle = math.degrees(math.atan2(diff[1], diff[0]))/2
    d_linear = math.hypot(*diff)/2
    rates = {key: pass_rate(v, gamma, angle)
             for key, (v, _, gamma, _) in FITS.items()}
    assert abs((1+d_linear)/2-(rates["A"]+1-rates["B"])/2) < 1e-12
    # Within the quoted arcs neither relevant projection crosses an extremum;
    # cosine is monotone there. Check endpoints of the physical 2-width boxes.
    extrema = {}
    for key in ["A", "B"]:
        v, dv, gamma, dg = FITS[key]
        angles = [gamma-2*dg, gamma+2*dg]
        assert all(abs(math.sin(math.radians(2*(angle-g)))) > .01 for g in angles)
        assert math.floor((angles[0]-angle)/90) == math.floor((angles[1]-angle)/90)
        endpoints = [pass_rate(w, g, angle) for w in (max(0,v-2*dv),min(1,v+2*dv))
                     for g in angles]
        extrema[key] = [min(endpoints), max(endpoints)]
    rz, rx = b
    ry = math.sqrt(1-vb**2)
    spin_plus, spin_minus = spinor(rz, rx, ry), spinor(rz, rx, -ry)
    for j in range(361):
        assert abs(real_linear_rate(spin_plus,j)-real_linear_rate(spin_minus,j)) < 1e-12
        assert abs(real_linear_rate(spin_plus,j)-pass_rate(vb,gb,j)) < 1e-12
    # For alpha1=+45 the normalized partner amplitudes are spin[0:2].
    # As a biphoton they multiply H/V-opposite REAL basis kets respectively.
    spin = spin_plus
    circular = abs((spin[0]-1j*spin[1])/math.sqrt(2))**2
    assert abs(circular-(1+ry)/2) < 1e-12
    return {"source": "Poh et al., arXiv:quant-ph/0608009v1, sections III,V,VI",
            "printed_v_dv_gamma_dgamma": FITS,
            "resolution_nm_FWHM_each_arm": .3,
            "registered_linear_discriminator": {
                "alpha2_deg_in_paper_convention": angle,
                "conditional_pass_probability": rates,
                "linear_trace_distance_lower_bound": d_linear,
                "equal_prior_correct": (1+d_linear)/2,
                "two_marginal_width_corner_extrema": extrema,
                "two_width_fixed_axis_correct_lower": (extrema["A"][0]+1-extrema["B"][1])/2,
                "joint_confidence_assigned": False},
            "B_unmeasured_circular": {"s3_magnitudes_possible_through": ry,
                                      "projector_probability_range": [(1-ry)/2,(1+ry)/2]},
            "five_nm_filter": {"virtual": .845,"direct_raw": .817,"direct_raw_error": .003,
                               "corrected": .858,"corrected_error": .003,
                               "raw_minus_virtual": .817-.845,
                               "corrected_minus_virtual": .858-.845,
                               "equivalent_flat_background_fraction": 1-.817/.858}}


def stable(x):
    if isinstance(x, float):
        return float(format(x, ".12g"))
    if isinstance(x, (list, tuple)):
        return [stable(v) for v in x]
    if isinstance(x, dict):
        return {k:stable(v) for k,v in x.items()}
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(stable(compute()), indent=2, sort_keys=True) + "\n"
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != data:
            raise SystemExit("independent results differ")
    else:
        path.write_text(data, encoding="utf-8", newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
