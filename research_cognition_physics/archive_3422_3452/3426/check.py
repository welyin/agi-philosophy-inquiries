"""Different endpoint gains on actual spatial and internal links of the same four-leg sea."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def sum_axes(x):
    return x[:, None, None] + x[None, :, None] + x[None, None, :]


def trig(k, theta):
    c, s = math.cos(theta), math.sin(theta)
    terms = np.array([2*c*np.sin(k), -2*s*np.sin(3*k)])
    base = terms.sum(axis=0)
    group = 2*(c*np.cos(k) - 3*s*np.cos(3*k))
    shape = 2*(np.sin(3*k) - 3*np.sin(k))
    shape_prime = 6*(np.cos(3*k) - np.cos(k))
    return terms, base, group, shape, shape_prime


def evaluate(rate, alpha, theta, gain, grid):
    _, f0, g0, h, hp = trig(grid, theta)
    b = f0 + alpha*(rate-1)*h
    f = rate**2*b
    g = rate**2*(g0 + alpha*(rate-1)*hp)
    df = 2*rate*b + rate**2*alpha*h
    ddf = 2*b + 4*rate*alpha*h
    dg = 2*g/rate + rate**2*alpha*hp
    x, y, z = np.ix_(f*f, f*f, f*f)
    dx, dy, dz = np.ix_(2*f*df, 2*f*df, 2*f*df)
    gx, gy, _ = np.ix_(g*g, g*g, g*g)
    dgx, dgy, _ = np.ix_(2*g*dg, 2*g*dg, 2*g*dg)
    second = sum_axes(df*df + f*ddf)
    dtheta = -2*rate**2*(math.sin(theta)*np.sin(grid) + math.cos(theta)*np.sin(3*grid))
    spin = sum_axes(f*dtheta)
    electric = magnetic = de = dm = energy = slope = curvature = torque = 0.
    for sign in (1, -1):
        internal = gain*(math.sqrt(5) + sign)/2
        m0 = internal*(math.sin(theta)+math.cos(theta))
        m = rate*m0
        m_theta = rate*internal*(math.cos(theta)-math.sin(theta))
        w = m*m + x + y + z
        e = np.sqrt(w)
        dw = 2*m*m0 + dx + dy + dz
        weight = 1/(4*w*e)
        ey = 1-y/w
        mag = 1-5*x*y/w**2
        eyp = -dy/w + y*dw/w**2
        magp = -5*((dx*y+x*dy)/w**2 - 2*x*y*dw/w**3)
        electric += np.mean(weight*gy*ey)
        magnetic += np.mean(weight*gx*gy*mag)
        de += np.mean(weight*(dgy*ey + gy*eyp - 1.5*gy*ey*dw/w))
        dm += np.mean(weight*((dgx*gy+gx*dgy)*mag + gx*gy*magp - 1.5*gx*gy*mag*dw/w))
        energy -= np.mean(e)
        slope -= np.mean(dw/(2*e))
        curvature -= np.mean((m0*m0 + second)/e - dw**2/(4*e**3))
        torque += np.mean((m*m_theta + spin)/e)
    matter = rate**2*2*(math.cos(theta) - 3*math.sin(theta))
    photon = math.sqrt(magnetic/electric)
    return {
        "rate": rate, "electric": float(electric), "magnetic": float(magnetic),
        "matter_speed": matter, "field_speed": photon,
        "field_to_matter_speed_minus_one": photon/matter - 1,
        "electric_log_slope": float(rate*de/electric), "magnetic_log_slope": float(rate*dm/magnetic),
        "field_speed_log_slope": float(rate*(dm/magnetic-de/electric)/2),
        "wave_admittance": math.sqrt(electric*magnetic),
        "admittance_log_slope": float(rate*(dm/magnetic+de/electric)/2),
        "energy": float(energy), "energy_rate_slope": float(slope),
        "energy_rate_curvature": float(curvature), "mixer_torque": float(torque),
    }


def uniform(cfg, pars, size):
    theta, gain = pars["angle"], pars["internal_ratio"]
    k = math.pi*((np.arange(size)+.5)/size-.5)
    raw = evaluate(1., 0., theta, gain, k)
    response_per_shape = evaluate(1., 1., theta, gain, k)["field_speed_log_slope"] - raw["field_speed_log_slope"]
    alpha = (2 - raw["field_speed_log_slope"])/response_per_shape
    data = []
    for a in (0., alpha):
        baseline = evaluate(1., a, theta, gain, k)
        assert abs(baseline["field_to_matter_speed_minus_one"]) < 1.e-7
        delta = cfg["oscillator_strength_check_step"]
        left, right = [evaluate(1 + h, a, theta, gain, k) for h in (-delta, delta)]
        difference = (math.log(right["field_speed"]) - math.log(left["field_speed"]))/(2*delta)
        assert abs(difference - baseline["field_speed_log_slope"]) < 1.e-7
        theta_slope = (right["mixer_torque"] - left["mixer_torque"])/(2*delta*pars["stiffness_per_site"])
        controls = [evaluate(n, a, theta, gain, k) for n in cfg["uniform_rates"]]
        probe = cfg["heldout_momentum_pi_units"]*math.pi
        _, f0, _, h, _ = trig(np.array([probe]), theta)
        for row in controls:
            n = row["rate"]
            relative = row["wave_admittance"]/baseline["wave_admittance"]
            row["interface_electric_reflection_from_flat"] = (1-relative)/(1+relative)
            kinetic = float(n**2*(f0 + a*(n-1)*h)[0])
            row["positive_heavy_light_at_probe"] = [math.hypot(n*m, kinetic) for m in pars["masses"]]
        data.append({"alpha": a, "at_one": baseline, "designs": controls,
                     "theta_slope_for_separate_uniform_free_mixer": theta_slope})
    return {"mesh": size, "field_log_slope_change_per_unit_alpha": response_per_shape,
            "calibrated_shape_gain": alpha, "models": data}


def modulated_trial(cfg, pars, alpha):
    n = cfg["variational_box_side"]
    k = 2*math.pi*np.arange(n)/n
    theta = pars["angle"]
    terms, f, _, _, _ = trig(k, theta)
    kinetic = sum_axes(f*f)
    energies = np.zeros(2)
    for mass in pars["masses"]:
        e = np.sqrt(mass**2 + kinetic)
        for j, arm in enumerate(terms):
            energies[j] -= np.mean((f*arm)[:, None, None]/e)
    ratios = np.array([-3*alpha/math.cos(theta), -alpha/math.sin(theta)])
    amplitude = cfg["rate_cosine_amplitude"]
    rows = []
    for harmonic in cfg["variational_axial_harmonics"]:
        q = 2*math.pi*harmonic/n
        cosines = np.cos(np.array([1, 3])*q)
        # x links carry displacement 1 or 3, while transverse links have no displacement along x.
        spatial = 2 + cosines
        shape = 5 + cosines
        limit = float(amplitude**2/2*(energies @ (spatial + ratios*shape)))
        assert limit < 0
        rows.append({"q": q, "harmonic": harmonic, "sea_energy_change_upper_bound_per_site": limit})
    return {"alpha": alpha, "one_axis_spatial_bond_expectations": energies.tolist(), "patterns": rows}


def auxiliary_link(cfg):
    detuning = cfg["detuning"]
    rates = np.array(cfg["rates"])
    hops = math.sqrt(detuning*cfg["nominal_effective_hop"])*rates
    matrix = np.diag([*(hops*hops/detuning), detuning])
    matrix[:2, 2] = matrix[2, :2] = hops
    spectrum = np.linalg.eigvalsh(matrix)
    ideal = hops.prod()/detuning
    return {"target_hop": ideal, "three_site_eigenvalues": spectrum.tolist(),
            "half_low_splitting": (spectrum[1]-spectrum[0])/2,
            "analytic_zero_energy_schur_diagonal": [0., 0.]}


def run(cfg):
    pars = json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    grids = [uniform(cfg, pars, n) for n in cfg["meshes"]]
    return {"uniform": grids, "mean_fixed_real_rate_trials": [
        modulated_trial(cfg, pars, a) for a in (0., grids[-1]["calibrated_shape_gain"])],
        "finite_bridge_calibration": auxiliary_link(cfg["link_calibration"])}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            verify(x, y)
    else:
        assert math.isclose(a, b, rel_tol=3.e-7, abs_tol=2.e-10), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data = run(cfg)
    target = HERE/"results.json"
    if parser.parse_args().check:
        verify(data, json.loads(target.read_text(encoding="utf8")))
        print("3426 endpoint controls, spatial and optical slopes, and finite instability verified")
    else:
        target.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
