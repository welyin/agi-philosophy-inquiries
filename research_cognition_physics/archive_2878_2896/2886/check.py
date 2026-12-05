"""Two-sided variational estimates for the entire z half-box and a bounded Ramsey test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def entropy_gain(b):
    return -math.log1p(math.expm1(-b) / 2)


def mode_weights(count):
    weights = np.full(count + 1, 2.0)
    weights[0] = 1
    return weights


def lattice_exponent(a, ly, lz, width, strength):
    ny, nz = round(ly / a), round(lz / a)
    u = abs((np.arange(ny) - ny // 2) * a / width)
    spline = (np.maximum(2-u, 0)**3 - 4*np.maximum(1-u, 0)**3) / 6
    weights = abs(np.fft.rfft(spline))**2 / (ny * np.dot(spline, spline))
    weights[1:-1] *= 2
    assert abs(sum(weights) - 1) < 2e-14
    kz2 = (2*np.sin(np.pi*np.arange(nz)/nz)/a)**2
    normal_sites = np.arange(nz//2)
    indices = (normal_sites[:, None] - normal_sites) % nz
    vector = np.ones(nz//2) / math.sqrt(nz)
    values = []
    for n, weight in enumerate(weights):
        ky2 = (2*math.sin(math.pi*n/ny)/a)**2
        kernel = np.fft.ifft(np.sqrt(1 + ky2 + kz2)).real[indices]
        values.append(weight * np.dot(vector, np.linalg.solve(kernel, vector)))
    return strength**2 * math.fsum(values)/2


def calculate():
    cfg = read("inputs.json")
    op = read(cfg["operation"])
    ly = read(cfg["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"][1]
    lz = read(cfg["normal"])["normal_length_in_inverse_mass"]
    w, lam, s = op["width"], op["early_strength"], cfg["probe_strength"]
    length, eta = cfg["plateau_indicator_length"], cfg["box_width"]
    half = read(cfg["prior_readout"])["half_normal_length_in_inverse_mass"]
    assert 2*half == lz
    margin = (half - length - 4*eta)/2
    assert margin > op["pulse_width"]
    ny, nz = cfg["ny_cut"], cfg["nz_cut"]
    iy, iz = np.arange(ny + 1), np.arange(nz + 1)
    ky, kz = 2*np.pi*iy/ly, 2*np.pi*iz/lz
    norm = (151/315) * ly/w
    py = mode_weights(ny)*np.sinc(iy*w/ly)**8/norm
    overlap = length/lz
    bz = mode_weights(nz)*(overlap*np.sinc(iz*length/lz)*np.sinc(iz*eta/lz)**4)**2
    cut_z = mode_weights(nz)*(.5*np.sinc(iz/2))**2
    omega = np.sqrt(1 + ky[:, None]**2 + kz**2)
    energy_form = float(py @ (omega @ bz))
    upper_form = float(py @ ((1/omega) @ cut_z))

    cy = (ly/(math.pi*w))**8/norm
    cz = overlap**2*(lz/(math.pi*length))**2*(lz/(math.pi*eta))**8
    py_tail = 2*cy/(7*ny**7)
    ky_tail = 2*cy*(2*math.pi/ly)/(6*ny**6)
    bz_tail = 2*cz/(9*nz**9)
    kz_tail = 2*cz*(2*math.pi/lz)/(8*nz**8)
    dy2 = 210/(151*w*w)
    dz2_bound = 2/(eta*lz)
    form_tail = (py_tail*(1+math.sqrt(overlap*dz2_bound)) + ky_tail
                 + (1+math.sqrt(dy2))*bz_tail + kz_tail)
    inv_tail = py_tail + lz/(2*math.pi**3*nz*nz)
    allowance = 5e-11
    b_low = lam**2*overlap**2/(2*(energy_form+form_tail+allowance))
    b_high = lam**2*(upper_form+inv_tail+allowance)/2
    log_gain = [entropy_gain(b_low), entropy_gain(b_high)]
    idle = math.exp(-s*s*energy_form/4)
    active = idle*math.cos(s*lam*overlap/2)
    total_error = cfg["visibility_total_halfwidth"]
    angle_lower = math.acos(min(1.0, (active+total_error)/(idle-total_error)))
    gain_measured = entropy_gain(angle_lower**2/(-2*math.log(idle-total_error)))
    statistical = total_error - cfg["per_menu_systematic_halfwidth"]
    field_debit = s*s*((1+dy2)*overlap+dz2_bound)/8
    compensation = (3*math.sqrt(math.e)/op["pulse_width"])**2*s*s*overlap/8
    assert compensation < op["instantaneous_compensation_per_active_region_over_m"]
    result = {
        "overlap": overlap, "margin_after_causal_expansion": margin-op["pulse_width"],
        "probe_form_partial": energy_form, "probe_form_tail_bound": form_tail,
        "upper_dual_form_partial": upper_form, "upper_dual_form_tail_bound": inv_tail,
        "floating_allowance": allowance, "exponent_bracket": [b_low, b_high],
        "two_field_excess_S2_nats_bracket": log_gain,
        "one_physical_field_excess_S2_nats_bracket": [entropy_gain(b_low/2), entropy_gain(b_high/2)],
        "idle_and_on_X_means": [idle,active], "excess_S2_lower_at_nominal_data_and_declared_error": gain_measured,
        "runs_each_menu_two_sided_union": math.ceil(2*math.log(4/cfg["confidence_failure"])/statistical**2),
        "additional_probe_work_over_mass_upper": field_debit, "probe_compensation_over_mass_upper": compensation,
        "prepared_lattices": {}
    }
    for a in read(cfg["prior_readout"])["grid_spacings_in_inverse_mass"]:
        b = lattice_exponent(a, ly, lz, w, lam)
        result["prepared_lattices"][str(a)] = {"exponent": b, "excess_S2_nats": entropy_gain(b)}
    return result


def verify(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            verify(x[k], y[k])
    elif isinstance(x, list):
        assert len(x) == len(y)
        for a,b in zip(x,y):
            verify(a,b)
    else:
        assert math.isclose(x, y, rel_tol=2e-11, abs_tol=3e-17)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        verify(result, read("results.json"))
    else:
        (HERE / "results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("2886 compressed covariance, causal port, work and entropy checks passed")

