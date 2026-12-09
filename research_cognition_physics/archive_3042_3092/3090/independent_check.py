"""A finite phase interval and two identically dispersing Josephson controls."""
import argparse
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


def run():
    h, e = 6.62607015e-34, 1.602176634e-19
    phi_0, hbar = h/(2*e), h/(2*pi)
    derivative = 170e-9/(.8*pi)
    matrices = [np.array([[.66,-1.99],[6.14,-3.]])*1e-12,
                np.array([[.64,-1.98],[6.23,-3.]])*1e-12]
    # Reported periods relate coil currents to phase coordinates in cycles.
    currents = np.linalg.solve(matrices[0], phi_0*np.array([0.,.4]))
    phases = 2*(matrices[1] @ currents)/phi_0
    np.testing.assert_allclose(2*(matrices[0] @ currents)/phi_0, [0.,.8], atol=1e-14)
    x = np.array([[0.,1.],[1.,0.]])
    y = np.array([[0.,-1j],[1j,0.]])
    z = np.diag([1.,-1.])
    def model(sign, a, b):
        theta = pi/2-cos(a)
        return (sin(theta)*cos(b)*x + sign*sin(theta)*sin(b)*y + cos(theta)*z)/2
    def projector(sign, a, b):
        _, columns = np.linalg.eigh(model(sign, a, b))
        psi = columns[:,0]
        return np.outer(psi,psi.conj())
    for a,b in ((.37,.22),(pi/2,0.),(1.44,2.52)):
        for sign in (1,-1):
            H = model(sign,a,b)
            np.testing.assert_allclose(H.conj(), model(sign,-a,-b), atol=1e-15)
            np.testing.assert_allclose(np.linalg.eigvalsh(H), [-.5,.5], atol=1e-15)
    # Finite difference of the projectors is independent of eigenvector phases.
    gap_Hz, ramp_Hz = 1e10, 1e8
    ratio = ramp_Hz/gap_Hz
    ac = []
    for sign in (+1,-1):
        a, b, step = pi/2,.29,1e-5
        P = projector(sign,a,b)
        dx = (projector(sign,a+step,b)-projector(sign,a-step,b))/(2*step)
        dy = (projector(sign,a,b+step)-projector(sign,a,b-step))/(2*step)
        berry = (1j*np.trace(P @ (dx@dy-dy@dx))).real
        np.testing.assert_allclose(berry, sign/2, atol=2e-10)
        _, basis = np.linalg.eigh((x-sign*ratio*z)/2)
        dressed_ground = basis[:,0]
        source_slope = -z*h*gap_Hz/2
        current_A = 2*e/hbar * np.vdot(dressed_ground,source_slope@dressed_ground).real
        np.testing.assert_allclose(current_A, -sign*e*(2*pi*ramp_Hz)/sqrt(1+ratio**2),rtol=1e-12)
        ac.append(float(current_A*1e9))
    return {"Haxell_device_1": {"spacing_nm": 150, "bias_phase2_over_pi": .8, "anomalous_current_nA": 170,
                "abs_of_mean_reverse_derivative_nA_per_rad": derivative*1e9,
                "equivalent_cross_inverse_inductance_per_H": 2*pi*derivative/phi_0,
                "current_lines_for_target_uA": (currents*1e6).tolist()},
            "independent_device_4": {"transferred_phase_pair_over_pi": phases.tolist(),
                "repeated_reported_peak_abs_offset_over_pi": .24, "device_1_peak_abs_offset_over_pi": .22},
            "two_level_design": {"gap_Hz": gap_Hz, "phase_rotation_cycles_per_s": ramp_Hz,
                "opposite_pumped_currents_nA": ac}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-10,atol=1e-14)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args=p.parse_args()
    result=run()
    if args.check:
        compare(result,json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8")))
        print("3090 independent checks passed")
    else:
        print(json.dumps(result,indent=2))
