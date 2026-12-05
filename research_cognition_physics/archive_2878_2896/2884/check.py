"""Equal bright records and quadratic stress versus two distinct local purities."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def purity_multiplier(order, distance):
    angle = 2 * np.pi * np.arange(order) / order
    return float(np.mean(np.exp(-2 * distance * (1 - np.cos(angle)))))


def spline(z):
    x = np.abs(z)
    return np.where(x < 1, (4 - 6*x*x + 3*x**3)/6,
                    np.maximum(2-x, 0)**3/6)


def evaluate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    x, _, z = cfg["shape"]
    w, amp, cut = cfg["box_spline_width"], cfg["amplitude"], cfg["cut"]
    n = np.arange(-cut, cut + 1)
    kz = 2*np.pi*n/z
    mu2 = 1 + (2*np.pi/x)**2
    omega = np.sqrt(mu2 + kz*kz)
    norm = 151*z/(315*w)
    weight = np.sinc(n*w/z)**8/norm
    vq = float(np.dot(weight, 1/(2*omega)))
    vp = float(np.dot(weight, omega/2))
    kmean = mu2 + 210/(151*w*w)
    coefficient = (z/(np.pi*w))**8/norm
    vp_tail = coefficient*(math.sqrt(mu2)/(7*cut**7) + 2*np.pi/z/(6*cut**6))
    d = amp**2/(4*vp)
    base = 1/(4*vq*vp)
    menu = {}
    for count in cfg["angles_in_menus"]:
        angle = 2*np.pi*np.arange(count)/count
        centers = np.column_stack((np.cos(angle), np.sin(angle)))
        assert np.allclose(centers.T@centers/count, np.eye(2)/2)
        assert np.linalg.norm(np.mean(centers, axis=0)) < 1e-14
        mu = base*purity_multiplier(count, d)
        port = math.exp(-vp*(np.pi/amp)**2/2)*np.mean(np.cos(np.pi*centers[:, 0]))
        menu[str(count)] = dict(local_purity=mu, local_S2=-math.log(mu),
                                bounded_ramsey=float(port))

    lattice = cfg["spacing"]
    sites = round(z/lattice)
    index = np.arange(sites)
    kx_grid = 2*np.sin(np.pi*lattice/x)/lattice
    w_grid = np.sqrt(1+kx_grid**2+(2*np.sin(np.pi*index/sites)/lattice)**2)
    column = np.fft.ifft(w_grid/2).real
    half = index[:sites//2]
    cov = column[(half[:, None]-half) % sites]
    profile = spline((half*lattice-cfg["z_center"])/w)
    profile /= np.linalg.norm(profile)
    d_half = float(amp**2/4 * profile@np.linalg.solve(cov, profile))
    for count in cfg["angles_in_menus"]:
        menu[str(count)]["half_lattice_purity_ratio_to_common_background"] = purity_multiplier(count, d_half)
    hgap = math.log(purity_multiplier(4, d_half)/purity_multiplier(8, d_half))

    radius, step = cfg["weyl_box_radius"], cfg["weyl_mesh_step"]
    scale = (2*radius)**4/(4*np.pi**2*vq*vp)
    tail = 4*base*math.erfc(radius)
    lipschitz = 4*math.sqrt(2/math.e) + 4*amp/math.sqrt(vp)
    rounding = scale*step/2*lipschitz
    stat = cfg["statistical_purity_tolerance"]
    shots = math.ceil(2*scale**2*math.log(400)/stat**2)
    error = stat + scale*cfg["product_bias"] + rounding + tail + 1e-8
    assert menu["4"]["local_purity"]-menu["8"]["local_purity"] > 2*error
    s2, t2 = 2*radius**2/vq, 2*radius**2/vp
    peak = 3*math.sqrt(math.e)/cfg["readout_duration"]
    return dict(vq=vq, vp=vp, vp_tail_upper=vp_tail, kmean=kmean, dark_local_base_purity=base,
                local_distance=d, regulated_half_distance=d_half, menus=menu,
                regulated_half_S2_8_minus_4=hgap, mean_added_field_energy_per_copy=amp**2/2,
                prep_negative_shift_bound=(3*math.sqrt(math.e)/cfg["preparation_duration"])**2*amp**2/(2*mu2),
                weyl=dict(box_estimator_scale=scale, purity_tail_bound=tail, rounding_bound=rounding,
                          per_menu_preparations=shots, total_purity_error_per_menu=error,
                          read_mean_field_work_per_copy_upper=(s2+kmean*t2)/8,
                          read_instantaneous_negative_shift_upper=peak**2*(s2/mu2+t2)/8))


def agree(actual, saved):
    if isinstance(actual, dict):
        assert set(actual) == set(saved)
        for key in actual:
            agree(actual[key], saved[key])
    else:
        assert math.isclose(actual, saved, rel_tol=1e-10, abs_tol=2e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    payload = evaluate()
    destination = HERE / "results.json"
    if parser.parse_args().check:
        agree(payload, json.loads(destination.read_text(encoding="utf8")))
    else:
        destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    print("2884 local dark-mode and regulated half-region purity PASS")
