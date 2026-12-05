"""Spatially different heat apertures on the same positive electrical junction."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
HARMONIC = 3
ASYMMETRY = 0.8


def sinc(flux):
    return float(np.sinc(flux))


def thermal_imaginary(flux):
    return (sinc(flux-HARMONIC) - sinc(flux+HARMONIC))/2


def response(flux, ratio, profile_sign):
    electrical = sinc(flux)
    if abs(electrical) < 1e-12 or abs(ratio) >= 1:
        raise ValueError("Choose a locked, subcritical operating point.")
    relative_phase = math.asin(ratio) - cmath.phase(electrical)
    heat = complex(electrical, profile_sign*ASYMMETRY*thermal_imaginary(flux))
    return 2-(cmath.exp(1j*relative_phase)*heat).real


def calculate():
    flux, r = 0.5, 0.6
    nodes = [1, 2, -1, -2]
    for f in nodes:
        assert abs(sinc(f)) + abs(thermal_imaginary(f)) < 1e-13
    # Directly integrate positive spatial densities, independently of the Fourier formula.
    abscissa, weights = np.polynomial.legendre.leggauss(96)
    x, weights = abscissa/2, weights/2
    for f in (0.0, 0.5, -0.5, 0.79, 1.0, 1.1, 2.0, 2.3, 3.0):
        ramp = np.exp(2j*math.pi*x*f)
        for sign in (-1, 1):
            density = 1+sign*ASYMMETRY*np.sin(2*math.pi*HARMONIC*x)
            assert np.min(density) > 0 and np.max(density) < 2
            direct = weights @ (density*ramp)
            assert abs(direct-complex(sinc(f), sign*ASYMMETRY*thermal_imaginary(f))) < 2e-14
        if abs(sinc(f)) > 1e-10:
            assert abs(response(f, 0., -1) - response(f, 0., 1)) < 1e-13
    tests = []
    expected = r*ASYMMETRY*12/(35*math.pi)
    for sign in (-1, 1):
        raw = [response(f, ratio, sign) for f, ratio in
               ((flux,r), (flux,-r), (-flux,r), (-flux,-r))]
        contrast = (raw[0]-raw[1]-raw[2]+raw[3])/4
        assert abs(contrast-sign*expected) < 1e-14
        assert min(raw) > 0
        tests.append(dict(sign=sign, heat_rates=[round(v, 10) for v in raw],
                          double_reversal=round(contrast, 10)))
    return dict(round=2306, observed_on_original_device=False, harmonic=HARMONIC,
                asymmetry=ASYMMETRY, symmetric_electrical_flux_fraction=flux,
                current_over_Ic_at_test_flux=r, current_over_Ic_zero=round(r*sinc(flux), 10),
                all_phase_null_nodes=nodes, odd_profiles=tests,
                maximum_per_setting_error_for_separation_strict=round(expected, 10),
                error_unit="zero-field coherent heat power at fixed two electrode temperatures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2306 independent result mismatch")
    else:
        with path.open("xb") as handle:
            handle.write(payload)
    print("2306 independent", hashlib.sha256(payload).hexdigest()[:12])
