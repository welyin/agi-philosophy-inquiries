"""Complete angular modes sharing the published nominal single-mode amplitude."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def angular_model():
    # Two forward angular bins and their exact reflected partners, in units hbar*k.
    momenta = np.array([1., .9, -1., -.9])
    dipole = np.full(4, 0.5)
    weight = .064/4     # Eq. 10, Aljunid et al., arXiv:0905.3734v1.
    symmetric = np.array([1, 1, 0, 0])/np.sqrt(2)
    antisymmetric = np.array([1, -1, 0, 0])/np.sqrt(2)
    rows = []
    for sign in (1, -1):
        probe = np.sqrt(2*weight)*symmetric + sign*1j*np.sqrt(1-2*weight)*antisymmetric
        overlap = np.vdot(dipole, probe)
        incident = np.vdot(probe, momenta*probe).real
        radiation = np.vdot(dipole, momenta*dipole).real
        local_gradient = np.vdot(dipole, momenta*probe)/overlap
        assert np.allclose(abs(probe)**2, [.5,.5,0,0])
        assert np.isclose(abs(overlap)**2, weight)
        assert np.isclose(radiation, 0)
        step = 0.00001
        local_samples = [np.vdot(dipole, np.exp(1j*t*momenta)*probe) for t in (-step,step)]
        derivative = (local_samples[1]-local_samples[0])/(2j*step*overlap)
        assert abs(derivative-local_gradient)<1e-9
        predictions = []
        for x in (-1., 0., 1.):
            eigenvalue = (x-1j)/(x+1j)
            scatter = np.eye(4)+(eigenvalue-1)*np.outer(dipole, dipole)
            outgoing = scatter@probe
            t = np.vdot(probe, outgoing)
            optical = 1 - (.064/2)*1j/(x+1j)
            assert np.allclose(scatter.conj().T@scatter, np.eye(4))
            assert abs(t-optical) < 1e-12
            transferred = incident - np.vdot(outgoing,momenta*outgoing).real
            prediction = 2*(1-t.real)*(local_gradient.real-radiation)-2*t.imag*local_gradient.imag
            assert abs(transferred-prediction)<1e-12
            derivative_state = (np.exp(-1j*step*momenta)*(scatter@(np.exp(1j*step*momenta)*probe))
                              - np.exp(1j*step*momenta)*(scatter@(np.exp(-1j*step*momenta)*probe)))/(2*step)
            assert abs(np.vdot(outgoing,derivative_state).imag-transferred)<1e-9
            predictions.append({"detuning_in_halfwidths": x,
                                "transmission": round(float(abs(t)**2),9),
                                "interference_phase_rad": round(float(np.angle(t)),9),
                                "apparatus_impulse_in_photon_units": round(float(transferred),9)})
        rows.append({"wavefront_sign": sign, "phase_gradient_real": round(float(local_gradient.real),9),
                     "phase_gradient_imaginary": round(float(local_gradient.imag),9), "predictions": predictions})
    return {"units": "single-mode nominal elastic scattering completion; momentum hbar*k",
            "overlap_probability": weight, "direction_cosines": momenta.tolist(), "rows": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(angular_model(), indent=2)+"\n").encode("utf8")
    file = HERE/"independent_results.json"
    if args.check:
        if file.read_bytes() != payload:
            raise ValueError("Saved angular calculation differs")
    else:
        file.write_bytes(payload)
    print("2480 independent", hashlib.sha256(payload).hexdigest()[:12])
