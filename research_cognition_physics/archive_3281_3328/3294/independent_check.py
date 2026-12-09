"""Reciprocal second scalar and a neutral tide, checked with thermal Fock matrices."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))


def oscillator(m, z, omega, kappa, times, levels):
    """Both mirrored wells give identical scalar moments and opposite first moments."""
    n = np.arange(levels)
    down = np.diag(np.sqrt(n[1:]), 1)
    eye = np.eye(levels)
    x = z*eye + (down+down.T)/np.sqrt(2*m*omega)
    p = 1j*np.sqrt(m*omega/2)*(down.T-down)
    x2 = x@x
    xp_rate = x@p + p@x
    eig, vec = np.linalg.eigh(x)
    energies = omega * (n + .5)
    weights = np.exp(-CFG["beta"]*energies)
    weights /= weights.sum()
    both = []
    for s in (-1, 1):
        U = (vec * np.exp(.5j*s*m*kappa*eig**2)) @ vec.T
        rho = (U * weights) @ U.conj().T
        def mean(op):
            return float(np.einsum("ij,ji->", op, rho).real)
        work = float(2*np.dot(energies, rho.diagonal().real-weights))
        slope = 2*mean(xp_rate)  # time derivative of 2*m*<x^2>, including both wells
        moments = []
        for t in times:
            phase = np.exp(-1j*energies*t)
            evolved = phase[:, None]*rho*phase.conj()[None, :]
            moments.append(float(2*m*np.einsum("ij,ji->", x2, evolved).real))
        both.append((work, slope, np.array(moments), mean(p)))
    return {"work": [both[0][0], both[1][0]], "slope": both[1][1]-both[0][1],
            "odd_Q": both[1][2]-both[0][2], "p_odd_at_positive_well": both[1][3]-both[0][3]}


def kernel_reads(mass, centre, omega, v, kappa, times, radii, order, acceleration):
    """Equatorial -Phi/G or inward radial acceleration/G, using the Gaussian position law."""
    nodes, w = hermgauss(order)
    w /= np.sqrt(np.pi)
    all_readouts = []
    for r in radii:
        slope = []
        odd = []
        for m, z, om, width in zip(mass, centre, omega, v):
            initial_x = z + np.sqrt(2*width)*nodes
            # Both kernels have K(x)=prefactor*(R²+x²)^(-exponent).
            prefactor, exponent = (r,1.5) if acceleration else (1.,.5)
            denom = r**2+initial_x**2
            gradient = -2*exponent*prefactor*initial_x/denom**(exponent+1)
            slope.append(float(4*m*kappa*(w@(initial_x*gradient))))
            osc_rows = []
            for t in times:
                c, d = np.cos(om*t), np.sin(om*t)
                values = []
                for sign in (-1, 1):
                    shift = sign*kappa*d/om
                    mu = z*(1+shift)
                    var = width*((c+shift)**2+d**2)
                    x_now = mu+np.sqrt(2*var)*nodes
                    values.append(2*m*prefactor*(w@((r*r+x_now*x_now)**(-exponent))))
                osc_rows.append(float(values[1]-values[0]))
            odd.append(osc_rows)
        all_readouts.append((np.asarray(slope), np.asarray(odd)))
    return all_readouts


def compute():
    m, z, om = [np.array(CFG[key]) for key in ("mass", "positive_trap_centres", "omega")]
    beta, kappa = CFG["beta"], CFG["kappa"]
    times = np.pi*np.array(CFG["time_over_pi"])
    v = 1/(2*m*om*np.tanh(beta*om/2))
    w = 8*m*(z*z+v)
    delta = CFG["extra_charge_per_mass_A"]*np.array([1., -w[0]/w[1]])
    eff = 1+CFG["extra_charge_per_mass_probe"]*delta
    assert CFG["extra_charge_per_mass_drive"] == 0
    analytic = 8*m[:, None]*kappa*np.sin(om[:, None]*times)/om[:, None] * (
        z[:, None]**2 + v[:, None]*np.cos(om[:, None]*times))
    work = kappa**2 * m*(z*z+v)
    fock_checks = []
    for levels in CFG["fock_levels"]:
        solutions = [oscillator(*args, kappa, times, levels) for args in zip(m,z,om)]
        num = np.array([s["odd_Q"] for s in solutions])
        num_work = np.array([s["work"] for s in solutions])
        num_slope = np.array([s["slope"] for s in solutions])
        num_p = np.array([s["p_odd_at_positive_well"] for s in solutions])
        np.testing.assert_allclose(num_p, 2*kappa*m*z, atol=1e-10)
        np.testing.assert_allclose(num, analytic, atol=1e-10)
        np.testing.assert_allclose(num_work, np.repeat(work[:,None], 2, axis=1), atol=1e-10)
        np.testing.assert_allclose(num_slope, kappa*w, atol=1e-10)
        fock_checks.append({"levels": levels, "passed_all_four_operator_tests": True})
    radii = CFG["probe_equatorial_radii"]
    spatial = {}
    for key, acceleration in [("minus_potential_over_G",False),("inward_acceleration_over_G",True)]:
        reads = [kernel_reads(m,z,om,v,kappa,times,radii,order,acceleration)
                 for order in CFG["gauss_hermite_orders"]]
        spatial[key] = []
        for radius, (slopes, vals), (old_slopes, old_vals) in zip(radii, reads[-1], reads[0]):
            np.testing.assert_allclose(slopes, old_slopes, atol=1e-11, rtol=0)
            np.testing.assert_allclose(vals, old_vals, atol=1e-11, rtol=0)
            universal, extra = vals.sum(axis=0), eff @ vals
            half_index = CFG["time_over_pi"].index(.5)
            np.testing.assert_allclose(extra[half_index]/universal[half_index], 1.4)
            spatial[key].append({"radius": radius, "initial_odd_slope_universal": slopes.sum(),
                                 "initial_odd_slope_with_second_scalar": eff@slopes,
                                 "relative_initial_slope_difference": (eff@slopes)/slopes.sum()-1,
                                 "odd_full_kernel_universal": universal.tolist(),
                                 "odd_full_kernel_with_second_scalar": extra.tolist()})
    initial = 2*(m @ (z*z+v))
    initial_other = 2*((m*eff) @ (z*z+v))
    curve = np.vstack((kappa*w, analytic[:, CFG["time_over_pi"].index(.5)]))
    np.testing.assert_allclose(kappa*w@eff, kappa*w.sum())
    np.testing.assert_allclose(curve[1]@eff, 1.4*curve[1].sum())
    return {"thermal_position_variances": v.tolist(), "slope_weights_without_kappa": w.tolist(),
            "second_charge_per_mass": delta.tolist(), "effective_probe_weights_per_mass": eff.tolist(),
            "pair_work_both_signs": work.tolist(), "sum_work_both_signs": work.sum(),
            "odd_total_inertial_momentum": 0, "odd_p_positive_well": (2*kappa*m*z).tolist(),
            "static_effective_monopoles": [2*m.sum(), 2*(m@eff)],
            "static_effective_quadrupoles": [initial, initial_other],
            "calibrated_initial_slopes": [kappa*w.sum(), kappa*w@eff],
            "odd_inertial_quadrupole_by_pair": analytic.tolist(),
            "odd_effective_quadrupole_universal": analytic.sum(axis=0).tolist(),
            "odd_effective_quadrupole_second_scalar": (eff@analytic).tolist(),
            "initial_slope_plus_delayed_Q_sensitivity_determinant": np.linalg.det(curve),
            "fock_checks": fock_checks, "finite_equatorial_probe": spatial}


def compact(data):
    if isinstance(data, (float, np.floating)):
        return 0.0 if abs(data)<1e-14 else float(f"{data:.11g}")
    if isinstance(data, dict):
        return {k:compact(v) for k,v in data.items()}
    if isinstance(data, list):
        return [compact(item) for item in data]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    output = compact(compute())
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert output == json.loads(path.read_text(encoding="utf-8"))
        print("3294 independent OK")
    else:
        path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
