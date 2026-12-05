"""Compare accelerated dipole response with energy in the same null aperture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial


HERE = Path(__file__).resolve().parent
WIDTH = 0.28
GAPS = (2.,4.,12.)


def bump_derivatives(s):
    # d^n exp(-1/z)/ds^n = exp(-1/z) P_n(s) / z^(2n)
    variable = Polynomial([0.,1.])
    z_poly = 1 - variable**2
    z = 1 - s*s
    p = Polynomial([1.])
    smooth = np.exp(-1/z)
    values = []
    for n in range(6):
        values.append(smooth*p(s)/z**(2*n)/WIDTH**n)
        p = z_poly*z_poly*p.deriv() + (4*n*variable*z_poly - 2*variable)*p
    return values


def compare(order):
    s, weight = np.polynomial.legendre.leggauss(order)
    derivatives = bump_derivatives(s)
    o1, o2 = GAPS[:2]
    g = derivatives[5] + (o1**2+o2**2)*derivatives[3] + (o1*o2)**2*derivatives[1]
    weights = weight*WIDTH
    tau0 = WIDTH*s
    norm = np.sqrt(weights @ (np.exp(-tau0)*g**2))
    g /= norm
    readouts = []
    for dilation in (1.,2.):
        tau = tau0+np.log(dilation)
        v = np.exp(tau)
        measured_field = np.sqrt(dilation)*g
        incident_field = measured_field/v
        w_v = weights*v
        inertial = w_v @ incident_field**2
        boost = w_v @ (v*incident_field**2)
        amplitudes = [np.sum(weights*measured_field*np.exp(1j*gap*tau)) for gap in GAPS]
        probabilities = [float(abs(z)**2) for z in amplitudes]
        assert abs(w_v @ incident_field) < 2e-8
        readouts.append([float(inertial),float(boost),*probabilities])
    return np.array(readouts)


def run():
    low = compare(256)
    high = compare(384)
    shift = float(np.max(abs(high-low)))
    assert shift < 2e-8
    assert np.allclose(high[:,0],1)
    assert np.isclose(high[1,1],2*high[0,1])
    assert np.max(high[:,2:4]) < 1e-17
    assert high[0,4] > 1e-10 and np.isclose(high[1,4],2*high[0,4])
    return dict(acceleration_and_kappa=1., gap_frequencies=list(GAPS),
                clock_halfwidth=WIDTH, proper_time_shifts=[0.,round(float(np.log(2.)),10)],
                columns=["inertial_energy_per_area","boost_energy_per_area",
                         "gap_2_excess_per_squared_coupling","gap_4_excess_per_squared_coupling",
                         "gap_12_excess_per_squared_coupling"],
                early_late_rows=np.round(high,12).tolist(),
                maximum_256_to_384_quadrature_shift=round(shift,12))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    encoded = json.dumps(run(),indent=2)+"\n"
    path = HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=json.loads(encoded):
            raise SystemExit("stored result differs")
    else:
        path.write_text(encoded,encoding="utf-8")
    print("2657 independent PASS",hashlib.sha256(encoded.encode()).hexdigest()[:12])
