"""Reconstruct the parking gate on five occupation bits and count parallel phase uses."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def exchange(i, j, angle):
    mat = np.eye(32, dtype=complex)
    for word in range(32):
        if ((word >> i) ^ (word >> j)) & 1:
            opposite = word ^ ((1 << i) | (1 << j))
            mat[word, word] = np.cos(angle)
            mat[opposite, word] = -1j * np.sin(angle)
    return mat


def verify():
    a,b,e,left,right = range(5)
    quarter = np.pi/2
    def bridge(j, t):
        before = exchange(a,j,quarter)
        return before @ exchange(j,b,t) @ before.conj().T
    be = exchange(b,e,quarter)
    park = be.conj().T @ bridge(right,quarter/2) @ bridge(left,-quarter/2) @ be
    eye = np.eye(32)
    active = eye[:,[1<<a,1<<b]]
    standby = eye[:,[(1<<left)+(1<<a)]]
    ready = np.column_stack([active,standby])
    residuals = []
    for theta in [-1.05, -.28, 0.0, .19, .86]:
        physical = park.conj().T @ exchange(a,b,theta) @ park
        expected = np.array([[np.cos(theta), -1j*np.sin(theta),0],
                             [-1j*np.sin(theta),np.cos(theta),0],
                             [0,0,1]],dtype=complex)
        residuals.append(np.linalg.norm(physical @ ready-ready @ expected))
    parked = park @ standby[:,0]
    empty_work = np.array([not((word & (1<<a)) or (word & (1<<b))) for word in range(32)])
    residuals.append(np.linalg.norm(parked[~empty_work]))
    ghz_rows = []
    sample = np.arange(29)*2*np.pi/29
    for m in range(1,5):
        # In the native +/- eigenbasis one exposure acts on exactly one qubit.
        vector = np.zeros(2**m,complex)
        vector[0] = vector[-1] = 1/np.sqrt(2)
        signal = []
        for theta in sample:
            evolve = np.array([1.],complex)
            for _ in range(m):
                evolve = np.kron(evolve,np.exp(1j*theta*np.array([-1,1])))
            signal.append(abs(np.vdot(vector, evolve*vector))**2)
        spectrum = np.fft.fft(signal)/len(signal)
        residuals.append(abs(spectrum[2*m]-0.25))
        ghz_rows.append({"simultaneous_unknown_actions_claimed":m, "observed_frequency":2*m,
                         "positive_frequency_coefficient":round(float(abs(spectrum[2*m])),8)})
    assert max(residuals)<1e-12
    return {"round":2702, "physical_Fock_dimension":32, "parking_column_checks":5,
            "unknown_angle_service_cost_witnesses":ghz_rows,
            "largest_discrepancy_12dp":round(float(max(residuals)),12)}


if __name__=="__main__":
    data = (json.dumps(verify(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2702 independent PASS",hashlib.sha256(data).hexdigest()[:12])
