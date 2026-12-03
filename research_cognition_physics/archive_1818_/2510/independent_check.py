"""Thermal probe gap scan for the finite radial shell in round 2510."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def shell(size):
    lo, hi, mass, beta = 1.4, 2.8, 8, 1.7
    step = (hi-lo)/(size+1)
    b = np.linspace(lo+step, hi-step, size)
    kin = (2*np.eye(size)-np.eye(size, k=1)-np.eye(size, k=-1))/(2*mass*step**2)
    spring = 4.5*(b-1.85)**2
    def spectrum(n):
        potential = (n+1)**2/6 + n**2*(5/6-1/b)
        return np.linalg.eigh(kin+np.diag(spring+potential))
    eh, uh = spectrum(-4)
    el, ul = spectrum(2)
    p = np.exp(-beta*(eh-eh[0]))
    p /= p.sum()
    weights = (abs(uh.T @ ul)**2)*p[:, None]
    freqs = eh[:, None]-el[None, :]
    force = (uh**2 @ p) @ (12/b**2)
    kinetic = p @ np.diag(uh.T @ kin @ uh)
    assert abs(weights.sum()-1)<1e-10
    assert abs(np.sum(weights*(freqs-10)**2)/12-force)<1e-10
    return freqs, weights, float(force), float(kinetic)


def response(y, duration):
    z = y*duration/(2*np.pi)
    rephased = duration*(np.sinc(z)/2+(np.sinc(z-1)+np.sinc(z+1))/4)
    return rephased**2/(2*np.pi*3*duration/8)


def rounded(x):
    return round(float(x), 9)


def calculate():
    tau, spacing, coupling, probe_beta = 4.0, 1.0, .001, .25
    m2 = (2*np.pi/tau)**2/3
    m4 = (2*np.pi/tau)**4/3
    freqs, weights, force, kin = shell(120)
    fourth_source = float(np.sum(weights*(freqs-10)**4))
    # Input bound based on the kinetic energy and the registered shell walls.
    assert kin <= 1.5
    lower_b, mass, k = 1.4, 8, 12
    bound4_source = ((k/lower_b)**2+k/(mass*lower_b**3)
                     +k/(mass*lower_b**2)*math.sqrt(2*mass*1.5))**2
    assert fourth_source <= bound4_source
    bound4_sample = bound4_source+6*(k/lower_b)**2*m2+m4
    alpha = spacing/(2*np.pi*coupling**2*(3*tau/8))
    u = coupling*tau/2
    cell_systematic = alpha*(math.sinh(u)**2-u**2)
    windows = []
    for count in (8, 16, 24):
        xs = (np.arange(-count, count)+.5)*spacing
        ys = np.array([np.sum(weights*response(x-freqs, tau))*spacing for x in xs])
        mass_seen = float(ys.sum())
        second_seen = float(ys @ ((xs-10)**2))
        tail = math.sqrt(max(0, 1-mass_seen)*bound4_sample)
        lo = (second_seen-m2)/k
        hi = (second_seen+tail-m2)/k
        assert lo <= force <= hi
        # Worst perturbation from the weak-coupling approximation for this window.
        rate_err = len(xs)*cell_systematic
        second_err = float(np.sum((xs-10)**2))*cell_systematic
        lo_drive = (second_seen-second_err-m2)/k
        hi_drive = (second_seen+second_err
                    +math.sqrt((max(0, 1-mass_seen)+rate_err)*bound4_sample)-m2)/k
        max_gap = max(abs(xs))
        windows.append(dict(distinct_positive_gaps=count, half_integer_max_gap=max_gap,
            sum_normalized_mass=rounded(mass_seen), corrected_partial_force=rounded(lo),
            linear_response_force_interval=list(map(rounded, [lo, hi])),
            interval_with_finite_drive_error=list(map(rounded, [lo_drive, hi_drive])),
            worst_excited_initial_probe_fraction=rounded(1/(1+math.exp(probe_beta*max_gap)))))
    return dict(used_units="hbar=1, Delta=a=1", grid_step=spacing, gap_pulse_duration=tau,
        initial_probe_beta=probe_beta, coupling=coupling, per_normalized_cell_drive_error=rounded(cell_systematic),
        line_variance=rounded(m2), line_fourth_moment=rounded(m4),
        initial_true_kinetic_energy_120=rounded(kin), assumed_calibration_kinetic_upper=1.5,
        source_fourth_moment_check=rounded(fourth_source),
        fourth_upper_after_finite_time_broadening=rounded(bound4_sample),
        true_force_by_position_60=rounded(shell(60)[2]), true_force_by_position_120=rounded(force),
        windows=windows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data=json.dumps(calculate(), ensure_ascii=False, indent=2)+"\n"
    target=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert target.read_text(encoding="utf-8")==data
    else:
        target.write_text(data, encoding="utf-8")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
