"""Two-channel BCS pairing fluctuations: direct bubbles, gradient and readout."""
import argparse
import json
from math import asin, sqrt, exp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def stiffness(x):
    return x*asin(x)/sqrt(1-x*x)


def invert(eta):
    lo, hi = 0., 1.
    for _ in range(70):
        middle = (lo+hi)/2
        if stiffness(middle) < eta:
            lo = middle
        else:
            hi = middle
    return (lo+hi)/2


def microscopic_checks():
    # xi = tan(u), Delta=1, both signs of bare dispersion are retained.
    abscissa, weights = np.polynomial.legendre.leggauss(72)
    u = abscissa*np.pi/2
    xi = np.tan(u)
    w = weights*np.pi/2 / np.cos(u)**2
    e = np.hypot(1., xi)
    for x in (0.09, 0.49, 0.86):
        reduced_bubble = (w @ (x*x/(2*e*(e*e-x*x))))
        assert np.isclose(stiffness(x), reduced_bubble, rtol=1e-10)
    for h in (0.004, 0.002):
        ep, em = np.hypot(1., xi+h), np.hypot(1., xi-h)
        propagator = (1 + (1+(xi+h)*(xi-h))/(ep*em))/(2*(ep+em))
        gradient = w @ (1/(2*e)-propagator) / h**2
        assert np.isclose(gradient, 1., rtol=2e-5)
    z, weights = np.polynomial.legendre.leggauss(12)
    phase = np.ones_like(z)
    m0 = sqrt(5)*(3*z*z-1)/2
    m1 = sqrt(15/2)*z*np.sqrt(1-z*z)
    m2 = sqrt(15/8)*(1-z*z)
    # m>0 use the standard complex harmonic modulus, after azimuthal integration.
    gram = lambda a, b: weights @ (a*b*z*z)/2
    multiplet = [gram(m, m) for m in (m0, m1, m2)]
    static_relaxed = multiplet[0] - gram(phase,m0)**2/gram(phase,phase)
    assert np.allclose(multiplet, [11/21, 3/7, 1/7])
    assert np.isclose(static_relaxed, 9/35)
    return {"static_coeff_m0_with_common_phase_relaxed":static_relaxed,
            "static_coeff_mplusminus1":multiplet[1],
            "static_coeff_mplusminus2":multiplet[2]}


def calculate():
    param = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    raman, arpes, si = param["raman"], param["arpes"], param["si"]
    line = raman["wavenumber_cm_inverse"]*100*si["c_m_per_s"]*si["h_J_s"]/(si["e_C"]*0.001)
    x = line/(2*arpes["large_gap_approx_meV"])
    eta = stiffness(x)
    assert np.isclose(invert(eta),x)
    # For a constant DOS, matched B1g Raman vertex and particle-hole symmetry,
    # the dimensionless residue of the positive-frequency singularity is F(x)^2/x^2/F'(x).
    def raman_weight(x):
        der = asin(x)/(1-x*x)**1.5 + x/(1-x*x)
        return (stiffness(x)/x)**2/der
    near = [{"x":v, "eta":stiffness(v),"intrinsic_Tcd_over_Tcs":exp(-stiffness(v)),
             "Raman_pole_weight_common_units":raman_weight(v)} for v in param["model"]["frequencies_over_pair_threshold"]]
    assert np.isclose(near[-1]["Raman_pole_weight_common_units"]/near[-1]["x"], .5, rtol=1e-5)
    return {"round":3098, "microscopic":microscopic_checks(), "Raman_energy_meV":line,
            "line_over_large_band_threshold": x,
            "line_over_small_band_threshold":line/(2*arpes["small_gap_approx_meV"]),
            "one_band_inversion_eta":eta,"one_band_intrinsic_Tcd_over_Tcs":exp(-eta),
            "tuning_cases":near,
            "gap_fraction_by_input_eta":[[v,invert(v)] for v in param["model"]["eta_test"]],
            "static_range_m1_over_m2_near_critical":sqrt(3.)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = ROOT/"results.json"
    def rounded(x):
        if isinstance(x, dict):
            return {k:rounded(v) for k,v in x.items()}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        return float(format(x, ".10g")) if isinstance(x, float) else x
    out = rounded(calculate())
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == out
        print("3098 pairing pole, independent electronic threshold and static projection verified")
    else:
        path.write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")

