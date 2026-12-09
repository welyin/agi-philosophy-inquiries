"""Shared one- and three-step Peierls exchange; current response of the full filled sea."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def trace_kernel(k, r, j):
    return (
        2*j*(np.sin(k) + r*np.sin(3*k)),
        2*j*(np.cos(k) + 3*r*np.cos(3*k)),
        -2*j*(np.sin(k) + 9*r*np.sin(3*k)),
    )


def response(r, j, masses, grid):
    f, derivative, curvature = trace_kernel(grid, r, j)
    x, y, z = np.ix_(f*f, f*f, f*f)
    gx, gy, _ = np.ix_(derivative**2, derivative**2, derivative**2)
    contact_vertex = (-curvature*f)[None, :, None]
    channels = []
    for m in masses:
        energy_squared = m*m + x + y + z
        energy = np.sqrt(energy_squared)
        electric = float(np.mean(gy*(1 - y/energy_squared)/(8*energy_squared*energy)))
        magnetic = float(np.mean(gx*gy*(1 - 5*x*y/energy_squared**2)/(8*energy_squared*energy)))
        contact = float(np.mean(contact_vertex/(2*energy)))
        uniform_para = float(np.mean(gy*(1 - y/energy_squared)/(2*energy)))
        channels.append({
            "mass": m, "electric": electric, "magnetic": magnetic,
            "contact": contact, "static_bubble_magnitude": uniform_para,
            "gauge_squared_speed_of_this_channel": magnetic/electric,
        })
    electric = 2*sum(c["electric"] for c in channels)
    magnetic = 2*sum(c["magnetic"] for c in channels)
    matter = 4*j*j*(1 + 3*r)**2
    return {
        "r": r, "matter_squared_speed": matter, "electric": electric, "magnetic": magnetic,
        "squared_speed_excess": magnetic/electric - matter, "channels_heavy_light": channels,
    }


def finite_wave(r, j, masses, grid, channels, q):
    x1 = trace_kernel(grid - q/2, r, j)[0][:, None, None]
    x2 = trace_kernel(grid + q/2, r, j)[0][:, None, None]
    f, derivative, _ = trace_kernel(grid, r, j)
    fy = f[None, :, None]
    fz = f[None, None, :]
    current_squared = derivative[None, :, None]**2
    spectra = []
    for m in masses:
        em = np.sqrt(m*m + x1*x1 + fy*fy + fz*fz)
        ep = np.sqrt(m*m + x2*x2 + fy*fy + fz*fz)
        pair_energy = em + ep
        overlap = current_squared*(1 + (m*m + x1*x2 - fy*fy + fz*fz)/(em*ep))/4
        spectra.append((2*overlap/pair_energy, pair_energy**2))
    static = 2*sum(c["contact"] - float(np.mean(s)) for c, (s, _) in zip(channels, spectra))

    def inverse(omega):
        return static - 2*sum(
            float(np.mean(s*omega**2/(pair_squared - omega**2))) for s, pair_squared in spectra
        )

    lo, hi = 0., 1.98*min(masses)
    assert inverse(lo) > 0 > inverse(hi)
    for _ in range(43):
        mid = (lo + hi)/2
        if inverse(mid) > 0:
            lo = mid
        else:
            hi = mid
    omega = (lo + hi)/2
    matter_scale = abs(float(trace_kernel(q, r, j)[0]))
    return {
        "q": q, "static_K_over_qhat_squared": static/(2*math.sin(q/2))**2,
        "response_kernel_zero": omega, "matter_sqrt_Eq2_minus_E02": matter_scale,
        "finite_phase_energy_ratio": omega/matter_scale,
    }


def study(cfg, size):
    j = cfg["J"]
    masses = [2*cfg["J_internal"]*math.cos(i*math.pi/5) for i in (1, 2)]
    grid = (np.arange(size) + .5)*math.pi/size - math.pi/2
    lo, hi = cfg["root_interval"]
    end_lo = response(lo, j, masses, grid)
    end_hi = response(hi, j, masses, grid)
    assert end_lo["squared_speed_excess"] > 0 > end_hi["squared_speed_excess"]
    for _ in range(43):
        mid = (lo + hi)/2
        if response(mid, j, masses, grid)["squared_speed_excess"] > 0:
            lo = mid
        else:
            hi = mid
    r = (lo + hi)/2
    root = response(r, j, masses, grid)
    for channel in root["channels_heavy_light"]:
        assert abs(channel["contact"] - channel["static_bubble_magnitude"]) < 5e-9
    # Two material-only readings at distinct bins; the r interval fixes the square-root branch.
    wave = np.array(cfg["calibration_kin_pi_units"])*math.pi
    measured = np.hypot(masses[1], trace_kernel(wave, r, j)[0])
    bands = np.sqrt(measured**2 - masses[1]**2)
    j_est = bands[0]/math.sqrt(3)
    r_est = bands[1]/(2*j_est) - .5
    assert abs(r_est - r) < 1e-14 and abs(j_est - j) < 1e-14
    p = np.array(cfg["oblique_holdout_pi_units"])*math.pi
    kinetic = float(np.sum(trace_kernel(p, r_est, j_est)[0]**2))
    mass_energies = [math.sqrt(m*m + kinetic) for m in masses]
    mistuned = []
    for shifted in (r - cfg["r_offset_control"], r + cfg["r_offset_control"]):
        value = response(shifted, j, masses, grid)
        mismatch = value["squared_speed_excess"]/value["matter_squared_speed"]
        mistuned.append({"r": shifted, "relative_squared_speed_mismatch": mismatch})
    return {
        "endpoint_flat_derivative": end_lo, "nearest_neighbor": end_hi, "root": root,
        "mistuned": mistuned,
        "material_calibration": {
            "light_energies": measured.tolist(), "J_inferred": j_est, "r_inferred": r_est,
            "oblique_heavy_light_energies": mass_energies, "oblique_beat": mass_energies[0] - mass_energies[1],
        },
        "holdout": [finite_wave(r, j, masses, grid, root["channels_heavy_light"], q)
                    for q in cfg["finite_wavevectors"]],
    }


def near(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(near(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(near(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=3e-9, abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data = {str(size): study(cfg, size) for size in cfg["meshes"]}
    out = HERE/"results.json"
    if args.check:
        assert near(data, json.loads(out.read_text(encoding="utf8")))
        print("3413 calibrated straight three-link current and finite-wavelength holdouts OK")
    else:
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
