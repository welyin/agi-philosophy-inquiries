"""Normal-mode drive on eight node coordinates; thermal overlaps via Wigner covariance."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rods(length):
    points = length * np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    out = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]:
        n = points[j] - points[i]
        n /= np.linalg.norm(n)
        row = np.zeros_like(points)
        row[j], row[i] = n, -n
        out.append(row.ravel())
    return np.array(out)


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s], [-s, c]])


def graph(links, k, h, extra):
    d = links[4] - links[5]
    return links.T @ np.diag([k]*4 + [h]*2) @ links + extra*np.outer(d, d)


def output():
    cfg = read(HERE / "inputs.json")
    f = read(HERE / cfg["mechanical_input"])
    bath = read(HERE / cfg["thermal_input"])
    temp_energy = bath["bath_temperature_K"]*bath["boltzmann_J_per_K"]
    hbar = cfg["h_planck_J_s"] / math.tau
    cal = f["calibration"]
    old_clock = f["holdout"]["clock_halfwidth_s"]
    mass = f["node_mass_kg"]
    drive = mass*cal["initial_width_accel_m_s2"]/2
    width = cfg["pulse_width_s"]
    links = rods(f["side_m"])
    x, d = (links[0] + links[2])/2, links[4] - links[5]
    k = mass*cal["rectangle_rad_s"]**2/2
    h = mass*cal["breathing_rad_s"]**2/2-k
    ratio = bath["observed_work_ratio"]
    def stiffness_ratio(extra):
        inv = np.linalg.pinv(graph(links,k,h,extra), hermitian=True)
        return (d@inv@d)/(x@inv@x)
    lo, hi = 0., 4.
    assert stiffness_ratio(lo) > ratio > stiffness_ratio(hi)
    for _ in range(60):
        mid = (lo+hi)/2
        if stiffness_ratio(mid)>ratio:
            lo = mid
        else:
            hi = mid
    matrix = graph(links,k,h,(lo+hi)/2)
    shear = d/np.linalg.norm(d)
    w = math.sqrt(shear@matrix@shear/mass)
    assert np.allclose(matrix@shear, mass*w*w*shear)
    delay = math.pi/w
    # y=(mass*w*q, p) in the normalized eight-vector shear direction.
    # Each branch couples with F b_d, the relative force with F (b_+-b_-).
    diff = drive*np.linalg.norm(d)
    kick = (diff/w)*np.array([2*math.sin(w*width/2)**2, math.sin(w*width)])
    var_q = hbar/(2*mass*w*math.tanh(hbar*w/(2*temp_energy)))
    def observables(error):
        # Exactly half a period is a minus sign. The residual I-R(e) needs a
        # half-angle diagonal so small positive timing errors survive roundoff.
        a = w*error
        dc, sn = 2*math.sin(a/2)**2, math.sin(a)
        yz = np.array([[dc,-sn],[sn,dc]])@kick
        branch_separation = np.linalg.norm(d)*np.linalg.norm(yz)/(mass*w)
        log_loss = var_q*float(yz@yz)/(2*hbar**2)
        return float(branch_separation), log_loss
    eps = cfg["relative_delay_error_witness_s"]
    # Direct matrix propagation provides a separate well-conditioned test at
    # the finite witness; it cannot resolve the attosecond limit.
    direct = kick+rotation(w*(delay+eps))@kick
    np.testing.assert_allclose(observables(eps)[0], np.linalg.norm(d)*np.linalg.norm(direct)/(mass*w), rtol=1e-11, atol=0)
    target = -math.log(cfg["visibility_min"])
    lo, hi = 0., eps
    for _ in range(120):
        mid = (lo+hi)/2
        if observables(mid)[1] < target:
            lo = mid
        else:
            hi = mid
    timing = (lo+hi)/2
    separation, loss = observables(eps)
    # Branch energy after both pulses in all five physical modes, excluding
    # translation and rigid rotation. This common energy need not refocus.
    eigen, vectors = np.linalg.eigh(matrix)
    keep = eigen > 1e-8
    freq = np.sqrt(eigen[keep]/mass)
    two = 2*np.abs(np.cos(freq*delay/2))
    pulse = 2*np.sin(freq*width/2)/freq
    branch_energy = []
    for link in links[4:]:
        fi = drive*(vectors[:,keep].T@link)
        branch_energy.append(float(np.sum((fi*pulse*two)**2)/(2*mass)))
    assert math.isclose(*branch_energy,rel_tol=1e-12)
    # Independent contrast bound for the optional symmetric uniform jitter:
    # loss(eps') >= loss(eps)*(eps'/eps)^2, by concavity of sine.
    uniform_bound = math.sqrt(math.pi)/(2*math.sqrt(loss))
    return dict(inferred_extra_stiffness_N_m=(mass*w*w/4-h/2),
                shear_frequency_rad_s=w, delay_s=delay,
                delay_offset_s=eps, log_visibility_loss=loss,
                single_pulse_peak_branch_separation_um=float(np.linalg.norm(d)*np.linalg.norm(kick)/(mass*w)*1e6),
                late_peak_branch_separation_um=separation*1e6,
                ideal_peak_branch_separation_m=observables(0)[0],
                max_offset_s_at_visibility_min=timing,
                peak_separation_m_at_visibility_min=observables(timing)[0],
                relative_delay_precision_at_visibility_min=timing/delay,
                legacy_clock_to_required_precision_ratio=old_clock/timing,
                ideal_two_pulse_mean_mechanical_work_per_branch_J=branch_energy,
                supplemental_uniform_delay_jitter_visibility_upper=uniform_bound)


def verify(actual, saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for k in actual:
            verify(actual[k],saved[k])
    elif isinstance(actual,list):
        assert len(actual)==len(saved)
        for a,b in zip(actual,saved):
            verify(a,b)
    else:
        assert math.isclose(actual,saved,rel_tol=3e-10,abs_tol=0.),(actual,saved)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=output()
    if args.check:
        verify(data,read(HERE/"independent_results.json"))
        print("3672 eight-coordinate independent check passed")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
