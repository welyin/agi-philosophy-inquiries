"""Check recoil sidebands of the transferred charge using a finite harmonic bridge."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pulse_probability(cutoff, charge, line, area, periods, U0, slope):
    """Rotating-frame solution for one complex pump, hbar*Omega=1."""
    f = 1-math.cos(2*math.pi*charge/12)
    creation = np.diag(np.sqrt(np.arange(1,cutoff)),k=-1)
    HA = np.diag(np.arange(float(cutoff)))
    HB = HA + U0*f*np.eye(cutoff) + slope*f*(creation+creation.T)
    energies,vectors = np.linalg.eigh(HB)
    nu = U0*f - (slope*f)**2 + line
    assert abs(energies[line]-nu)<1e-9
    duration = 2*math.pi*periods
    hopping = area/duration
    drive = hopping*np.eye(cutoff)
    h = np.block([[HA,drive],[drive,HB-nu*np.eye(cutoff)]])
    d,unitary = np.linalg.eigh(h)
    end = unitary@(np.exp(-1j*d*duration)*unitary[0,:].conjugate())
    in_B = vectors.T@end[cutoff:]
    return abs(in_B[line])**2, float(np.vdot(in_B,in_B).real - abs(in_B[line])**2)


def solve():
    # Omega, U0, the electromechanical slope and pulse duration are independent
    # design choices of this readout. Previous density couplings do not fix them.
    U0,slope,area,periods = 6.,1.,.1,2
    rows = {}
    tail = math.sinh(area)-area
    for q in (-2,3):
        f = 1-math.cos(2*math.pi*q/12)
        S = (f*slope)**2
        probs = [math.exp(-S)*S**n/math.factorial(n) for n in range(3)]
        rates = []
        for n,p in enumerate(probs):
            a = pulse_probability(22,q,n,area,periods,U0,slope)
            b = pulse_probability(30,q,n,area,periods,U0,slope)
            assert np.allclose(a,b,atol=1e-10,rtol=1e-9)
            assert 0 <= a[0] <= 1 and a[1] < tail**2 + 1e-14
            bounds = [(max(0,area*math.sqrt(p)-tail))**2, (area*math.sqrt(p)+tail)**2]
            assert bounds[0] < a[0] < bounds[1]
            rates.append(round(float(a[0]),10))
        rows[str(q)] = {
            "equilibrium_shift_in_xzpf": round(-2*f*slope,9),
            "S_and_reorganization_energy_in_hbarOmega": round(S,9),
            "zero_phonon_bridge_work_in_hbarOmega": round(U0*f-S,9),
            "vertical_mean_work_in_hbarOmega": round(U0*f,9),
            "P0_P1_P2": [round(p,9) for p in probs],
            "I1_over_I0": round(S,9), "I2_over_I0": round(S**2/2,9),
            "finite_pulse_target_probability_n0_n1_n2": rates,
        }
    assert rows["3"]["I2_over_I0"] == 16*rows["-2"]["I2_over_I0"]
    return {"U0_over_hbarOmega":U0, "slope_times_xzpf_over_hbarOmega":slope,
            "pulse_area":area, "pulse_duration_oscillator_periods":periods,
            "off_target_B_subspace_probability_upper_bound":round(tail**2,12),
            "q_rows":rows}


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=solve()
    path=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(path.read_bytes())
        print("3173 independent OK: electric work, displacement, two charges and finite pulse sidebands")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
