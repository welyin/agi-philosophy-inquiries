"""Two internal clocks on a finite support and an independent pendulum phase check."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def free_support(m, support, target_hz, displacement):
    omega0 = 2*math.pi*target_hz
    spring = omega0**2 / (1/m + 1/support)
    # Positions in inertial coordinates are endpoint 1, support, endpoint 2.
    mass = np.diag([m,support,m])
    stiff = spring*np.array([[1,-1,0],[-1,2,-1],[0,-1,1]],float)
    root_inverse = np.diag(1/np.sqrt(np.diag(mass)))
    freq2, vectors = np.linalg.eigh(root_inverse @ stiff @ root_inverse)
    assert abs(freq2[0]) < 1e-12
    frequencies = np.sqrt(freq2[1:])/(2*math.pi)
    alpha = m/(support+m)
    expected_hz = target_hz*np.sqrt([1-alpha,1+alpha])
    assert np.max(abs(frequencies-expected_hz)) < 1.e-12
    # Only the left spring is extended initially. Velocities vanish.
    initial = np.array([displacement,0.,0.])
    accel = -np.linalg.solve(mass,stiff @ initial)
    qs_ddot = np.array([accel[0]-accel[1],accel[2]-accel[1]])
    assert abs(qs_ddot[1]/qs_ddot[0]-alpha)<1.e-12
    assert abs(np.diag(mass) @ accel) < 1e-12
    t = 0.25/target_hz
    phases = np.cos(t*np.sqrt(np.maximum(freq2, 0)))
    positions = root_inverse @ vectors @ (phases*(vectors.T @ np.linalg.inv(root_inverse) @ initial))
    local = positions[[0,2]]-positions[1]
    cos_low, cos_high = np.cos(2*math.pi*t*frequencies)
    expected_local = displacement*np.array([cos_high+cos_low,cos_high-cos_low])/2
    assert np.max(abs(local-expected_local)) < 1.e-12
    return dict(support_kg=support,end_mass_kg=m,spring_N_m=spring,local_clock_Hz=target_hz,
                cross_to_self_initial_acceleration=alpha,normal_frequencies_Hz=frequencies.tolist(),
                normal_frequency_product_Hz2=float(np.prod(frequencies)),
                exact_splitting_Hz=float(frequencies[1]-frequencies[0]),
                rotating_wave_splitting_Hz=alpha*target_hz,
                support_force_from_single_extension_N=float(support*accel[1]),
                relative_displacements_at_quarter_local_period_m=local.tolist())


def run():
    frequency_uncoupled, frequency_tightly_coupled = 0.6866, 0.6893
    drift_hz = frequency_tightly_coupled-frequency_uncoupled
    drift_s = 180
    return dict(free_three_mass_readouts=[free_support(1.,M,1.,0.01) for M in (1.,4.)],
                auckland_video=dict(slow_mode_Hz=[frequency_uncoupled,frequency_tightly_coupled],
                                    relative_shift=drift_hz/frequency_uncoupled,
                                    phase_over_pi_at_180_s=2*drift_hz*drift_s,
                                    time_to_opposite_phase_s=1/(2*drift_hz)))


def agree(v,w):
    if isinstance(v,dict):
        return v.keys()==w.keys() and all(agree(x,w[k]) for k,x in v.items())
    if isinstance(v,list):
        return len(v)==len(w) and all(agree(x,y) for x,y in zip(v,w))
    return math.isclose(v,w,rel_tol=1e-11,abs_tol=1e-14)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    out = run()
    if parser.parse_args().check:
        assert agree(out,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3071 local self-clocks, full free-support spectrum and observed pendulum phase checks passed")
    else:
        print(json.dumps(out,indent=2))
