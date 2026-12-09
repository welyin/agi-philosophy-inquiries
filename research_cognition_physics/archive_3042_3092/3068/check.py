"""Test energy-current algebra, independent-record mismatch, and a joint transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def comm(a, b):
    return a@b-b@a


def run():
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    demo, exp = inp["demo"], inp["reported"]
    delta, j = demo["gap"], demo["exchange_strength"]
    x = np.array([[0,1],[1,0]], dtype=complex)
    y = np.array([[0,-1j],[1j,0]])
    left, right = np.diag([1,0]), np.diag([0,1])
    identity = np.eye(2)
    psi = np.array([1,-1j])/math.sqrt(2)
    state = np.kron(psi, np.array([1,1j])/math.sqrt(2))
    widths = []
    for part in demo["fractions"]:
        hl, hr = delta*left+part*j*x, delta*right+(1-part)*j*x
        bracket = comm(hl,hr)
        assert np.allclose(bracket, 1j*delta*j*y)
        current = float(np.vdot(psi, 1j*bracket@psi).real)
        errors = [np.linalg.norm((np.kron(identity, meter)-np.kron(local,identity))@state)
                  for meter,local in ((delta*left,hl),(delta*right,hr))]
        assert abs(current) <= 2*errors[0]*errors[1]+1e-13
        widths.append({"left_bond_fraction":part, "current_at_quarter_cycle":current,
                       "commutator_min_singular":float(np.linalg.svd(bracket,compute_uv=False)[-1]),
                       "test_mismatch_product":float(errors[0]*errors[1])})

    # Both ends can agree on occupation throughout a *joint* coherent swap.
    isometry = np.eye(4, dtype=complex)[:,[0,3]]
    coupling = j*isometry@x@isometry.conj().T
    constraint = np.kron(left,identity)-np.kron(identity,left)
    assert np.allclose(comm(coupling,constraint),0)
    numerator = isometry@np.array([1,0])
    time = math.pi/(4*j)
    evolved = math.cos(j*time)*numerator -1j*math.sin(j*time)*(coupling@numerator)/j
    decoded = isometry.conj().T@evolved
    assert np.allclose(decoded,psi)
    assert np.linalg.norm(constraint@evolved) == 0
    reduced = evolved.reshape(2,2)@evolved.reshape(2,2).conj().T
    joint_current = 1j*comm(coupling,np.kron(delta*right,identity))
    assert math.isclose(float(np.vdot(evolved,joint_current@evolved).real),delta*j)
    assert abs(reduced[0,1])<1e-14
    freq, gap = exp["population_frequency_Hz"], exp["microwave_transition_Hz"]
    half_transfer_s = 1/(2*freq)
    peak_floor = math.sqrt(gap*(freq/2)/2)
    integrated_floor = math.sqrt(gap/(4*math.pi*half_transfer_s))
    from_dipole = 2*exp["theoretical_C3_over_h_MHz_um3"]*1e6/exp["separation_um"]**3
    width = exp["separation_calibration_relative"]
    return {"bond_conventions":widths, "joint_hopping_current":float(np.vdot(evolved,joint_current@evolved).real),
            "joint_occupation_constraint_error":0.0,
            "ideal_peak_common_error_floor_over_h_Hz":peak_floor,
            "ideal_half_swap_common_error_floor_over_h_Hz":integrated_floor,
            "half_swap_s_from_reported_frequency":half_transfer_s,
            "frequency_Hz_from_separate_dipole_calculation":from_dipole,
            "geometric_input_box_Hz":[from_dipole/(1+width)**3,from_dipole/(1-width)**3]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        frozen=json.loads((HERE/"results.json").read_text(encoding="utf8"))
        for row, prior in zip(result.pop("bond_conventions"),frozen.pop("bond_conventions"),strict=True):
            np.testing.assert_allclose(list(row.values()),list(prior.values()),rtol=1e-12)
        assert result.keys()==frozen.keys()
        for key,val in result.items():
            np.testing.assert_allclose(val,frozen[key],rtol=1e-12,atol=0)
        print("3068 independent ledgers, coherent exchange, and frequency checks pass")
    else:
        print(json.dumps(result,indent=2))
