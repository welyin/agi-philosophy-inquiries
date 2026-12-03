"""Recover two paired-day width holdouts and verify energy-preserving port extensions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
# Breton et al., Table 3: (fitted orbital FWHM [degree], printed standard error).
# Use every valid eclipse at 820/1950 MHz whenever the two bands are one day apart.
PAIRINGS = {
    "MJD_53211_53212": ([(1.49,.04),(1.35,.06)],[(1.19,.07),(1.21,.03)]),
    "MJD_53379_53378": ([(1.48,.06),(1.36,.07)],[(1.31,.03),(1.30,.06)])
}


def mean_and_box(rows):
    # Rectangular, simultaneous membership assumption; no correlation estimate.
    return tuple(np.mean(rows, axis=0))


def check_widths():
    baseline = (820/1950)**(1/3)
    extrema = [(795/2250)**(1/3), (845/1650)**(1/3)]
    results = {}
    for name, (low, high) in PAIRINGS.items():
        w_lo, err_lo = mean_and_box(low)
        w_hi, err_hi = mean_and_box(high)
        residual = w_hi - baseline*w_lo
        permitted = [w_hi-err_hi-extrema[1]*(w_lo+err_lo),
                     w_hi+err_hi-extrema[0]*(w_lo-err_lo)]
        results[name] = {"mean_observed_low_high_deg": [w_lo,w_hi],
                         "centre_frequency_predicted_high_deg": baseline*w_lo,
                         "nominal_high_minus_prediction_deg": residual,
                         "residual_if_effective_frequencies_and_errors_in_boxes_deg": permitted}
    assert results["MJD_53211_53212"]["residual_if_effective_frequencies_and_errors_in_boxes_deg"][0]<0
    assert results["MJD_53379_53378"]["residual_if_effective_frequencies_and_errors_in_boxes_deg"][0]>.06
    return {"conditional_width_ratios_over_band":extrema, "pairs":results}


def check_ports(fraction):
    # Two polarization modes in each of three energy-degenerate destinations.
    # Detector sees exactly the same Jones contraction for all input states.
    rotation = np.array([[1,1j],[1j,1]])/np.sqrt(2)
    transmitted = np.sqrt(fraction)*rotation
    rest = np.sqrt(1-fraction)*np.eye(2)
    zero = np.zeros((2,2))
    stokes = [np.eye(2),np.diag([1,-1]),np.array([[0,1],[1,0]]),
              np.array([[0,-1j],[1j,0]])]
    outputs = []
    for material, sky in [(rest,zero),(zero,rest)]:
        iso = np.vstack([transmitted,material,sky])
        np.testing.assert_allclose(iso.conj().T@iso, np.eye(2), atol=1e-12)
        # QR supplies an actual unitary completion; first two columns may carry
        # individual phases, remove these to recover the declared isometry.
        unitary, triangular = np.linalg.qr(iso, mode="complete")
        for i in range(2):
            unitary[:,i] *= triangular[i,i] / abs(triangular[i,i])
        np.testing.assert_allclose(unitary[:,:2],iso,atol=1e-12)
        np.testing.assert_allclose(unitary.conj().T@unitary,np.eye(6),atol=1e-12)
        out = iso[:,0]
        s = [np.vdot(out[:2],obs@out[:2]).real for obs in stokes]
        outputs.append([s,np.vdot(out[2:4],out[2:4]).real,
                        np.vdot(out[4:6],out[4:6]).real])
    np.testing.assert_allclose(outputs[0][0],outputs[1][0],atol=1e-12)
    return {"normalized_illustration_transmission":fraction,
            "detector_stokes_illustrative_convention":outputs[0][0],
            "material_energy_for_two_extensions": [x[1] for x in outputs],
            "other_direction_energy_for_two_extensions": [x[2] for x in outputs]}


def rounded(obj):
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(float(obj),9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data = {"round":2348, "widths":rounded(check_widths()),
            "model":rounded(check_ports(.11)),"observed_local_heat":None}
    content=(json.dumps(data,indent=2,allow_nan=False)+"\n").encode()
    stored=HERE/"independent_results.json"
    if args.check:
        if content!=stored.read_bytes():
            raise SystemExit("2348 independent mismatch")
    else:
        with stored.open("xb") as file:
            file.write(content)
    print("2348 independent",hashlib.sha256(content).hexdigest()[:12])


if __name__=="__main__":
    main()
