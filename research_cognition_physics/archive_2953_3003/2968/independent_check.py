"""Check the real membrane record using a finite-bandwidth covariance evolution."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
HBAR = 6.62607015e-34/(2*math.pi)


def calculate():
    # Primary report: Teufel et al. Fig. 1 and text below Eq. (2), SI frequencies in Hz.
    tau = 2*math.pi
    mass = 85e-15
    omega, kappa, gamma = np.array([9.357e6, 10.56e6, 24.4])*tau
    omega_c = 6.707e9*tau
    pump = 7.8e-9
    thermal = 90
    coherent_amplitude = 2*math.sqrt(pump/(HBAR*omega_c*kappa))
    g = 230*tau*coherent_amplitude
    drift = np.array([[-gamma/2,omega,0],[-omega,-gamma/2,-2*g],[0,0,-kappa/2]])
    diffusion = np.diag([gamma*(thermal+0.5),gamma*(thermal+0.5),kappa/2])
    operator = np.kron(drift,np.eye(3))+np.kron(np.eye(3),drift)
    covariance = np.linalg.solve(operator,-diffusion.reshape(-1)).reshape(3,3)
    assert np.linalg.norm(drift@covariance+covariance@drift.T+diffusion) < 0.01
    occupancy = (covariance[0,0]+covariance[1,1]-1)/2
    exact_excess = g*g*(kappa+gamma)/(gamma*(((kappa+gamma)/2)**2+omega**2))
    assert math.isclose(occupancy-thermal,exact_excess,rel_tol=1e-10)
    observed_n = 2.2e4
    observed_Sx = 8.8e-35
    inferred_SF = 4*mass*HBAR*omega*gamma*(observed_n-thermal)
    eta = HBAR**2/(observed_Sx*inferred_SF)
    assert .016 < eta < .019
    return {"covariance_steady_quanta":float(occupancy),
            "finite_mechanical_linewidth_shift_from_narrow_limit":float(
                occupancy-thermal-g*g*kappa/(gamma*((kappa/2)**2+omega**2))),
            "inferred_peak_noise_product_efficiency":float(eta),
            "published_homodyne_efficiency":0.02,
            "peak_added_bath_power_from_measured_area_W":float(HBAR*omega*gamma*(observed_n-thermal)),
            "same_optical_peak_cross_to_independent_variance_ratio":.14/(1-.14),
            "SQL_body_fW":91.4}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write",action="store_true")
    flags.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=BASE/"independent_results.json"
    values=calculate()
    if args.write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        ref=json.loads(path.read_bytes())
        assert ref.keys()==values.keys()
        assert all(math.isclose(val,ref[k],rel_tol=3e-9,abs_tol=1e-28) for k,val in values.items())
        print("2968 independent finite-linewidth covariance and noise product checked.")
