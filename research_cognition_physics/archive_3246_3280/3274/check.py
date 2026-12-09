"""Hydrogen two-photon spectrum from the nonrelativistic l=1 Coulomb resolvent."""
import argparse
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
GAP = 3/8


def overlap_derivatives(n, beta, kappa):
    # Laplace integral of the l=1 Sturmian times r^3, and its first two derivatives.
    a, b = beta-kappa, beta+kappa
    size = sqrt((n+1)*(n+2)*(n+3))
    p0 = a**n
    p1 = n*a**(n-1) if n else 0.
    p2 = n*(n-1)*a**(n-2) if n > 1 else 0.
    k = n+4
    f1 = size / b**k * (p1-k*p0/b)
    f2 = size / b**k * (p2-2*k*p1/b+k*(k+1)*p0/b**2)
    return f1, f2


def ordered(omega, ranks):
    kappa = np.sqrt(0.25+2*omega)
    total = np.zeros_like(kappa)
    for n in range(ranks):
        df, _ = overlap_derivatives(n, 1., kappa)
        di, ddi = overlap_derivatives(n, .5, kappa)
        vf = -2*(2*kappa)**2*df
        vi = (2*kappa)**2*(-2*di-ddi)/(2*sqrt(2))
        total += vf*vi/(kappa*(n+2)-1)
    return total


def observables(params, orders, ranks):
    nodes, weights = leggauss(orders)
    units = 4/(27*pi) / params["inverse_alpha"]**6 / params["atomic_time_s"]
    reduced = 1/(1+1/params["proton_over_electron_mass"])

    def spectral_density(y, variant="full"):
        w = GAP*y
        left = ordered(w, ranks)
        right = ordered(GAP-w, ranks)
        if variant == "incoherent":
            square = left**2+right**2
        else:
            square = (left+right)**2
        return units*GAP*(w*(GAP-w))**3*square

    def integral(lo, hi, variant="full"):
        y = lo+(nodes+1)*(hi-lo)/2
        return float(weights @ spectral_density(y,variant)*(hi-lo)/2)

    lam = params["vacuum_hc_eV_nm"]/(params["hartree_eV"]*GAP*reduced)
    lo, hi = [lam/x for x in reversed(params["hydrogen_window_nm"])]
    total = integral(0,1)
    single = 2*reduced*integral(lo,hi)
    overlap_lo, overlap_hi = max(lo,1-hi), min(hi,1-lo)
    both = reduced*integral(overlap_lo,overlap_hi) if overlap_hi > overlap_lo else 0.
    ni = total*params["nickel_Z"]**6
    corrected = ni+params["nickel_published_two_dipole_relativistic_shift_per_s"]
    corrected += params["nickel_published_magnetic_contribution_per_s"]
    return {"infinite_nuclear_mass_2E1_rate_per_s":total, "reduced_mass_H_rate_per_s":reduced*total,
            "incoherent_time_order_rate_per_s":reduced*integral(0,1,"incoherent"),
            "UV_photon_energy_fractions":[lo,hi],"H_window_singles_per_s":single,
            "H_window_events_with_both_per_s":both, "H_window_events_with_either_per_s":single-both,
            "fraction_of_events_inside_central_half_in_tagged_photon_energy":integral(.25,.75)/total,
            "nickel_E1E1_only_ps":1.e12/ni, "nickel_with_published_corrections_ps":1.e12/corrected}


def calculate():
    params = json.loads((HERE/"inputs.json").read_bytes())
    main = observables(params,64,36)
    alt = observables(params,40,20)
    for key in main:
        np.testing.assert_allclose(main[key], alt[key], rtol=3e-8, atol=2e-9)
    return main


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    data = calculate()
    out = HERE/"results.json"
    if cli.parse_args().check:
        saved = json.loads(out.read_bytes())
        for name in data:
            np.testing.assert_allclose(data[name],saved[name],rtol=1e-10)
        print("3274 full Coulomb spectrum, two photon-window conventions and ion lifetime checked")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
