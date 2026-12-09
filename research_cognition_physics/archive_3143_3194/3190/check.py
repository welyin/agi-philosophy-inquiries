"""Static cell, directional phonon, energy-weighted Bragg fractions in the Rabec et al. lattice."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def cell(data, ideal=False, grid=35, n_relative=1.0, depth_scale=1., spacing_scale=1.):
    n = grid
    pars = data["triangle"]
    x, y = np.meshgrid(2*np.pi*np.arange(n)/n, 2*np.pi*np.arange(n)/n, indexing="ij")
    h = np.fft.fftfreq(n, 1/n)
    i, j = np.meshgrid(h, h, indexing="ij")
    ratio, angle, rel1 = 1., 2*np.pi/3, 1.
    if not ideal:
        ratio = pars["k1_over_k0"]
        angle, rel1 = np.pi*pars["angle_over_pi"], pars["relative_strength_1"]
    reciprocal = np.array([[1, 0], [ratio*np.cos(angle), ratio*np.sin(angle)]])
    gx, gy = i+reciprocal[1, 0]*j, reciprocal[1, 1]*j
    wave = 4*np.pi/(np.sqrt(3)*pars["period_um"]*1e-6*spacing_scale)
    mu_J = pars["kB_J_K"]*pars["mu0_over_kB_nK"]*1e-9
    recoil = pars["hbar_Js"]**2 * wave**2 / (2*pars["mass_kg"]*mu_J)
    kinetic = recoil*(gx**2+gy**2)
    pot = -(pars["V_peak_to_peak_over_mu0"]/pars["V_peak_to_peak_over_cosine_amplitude_approx"])*depth_scale*(
        np.cos(x)+rel1*np.cos(y)+pars["relative_strength_2"]*np.cos(-x-y+np.pi*pars["phase_over_pi"]))
    psi = np.ones_like(x)
    for iteration in range(2000):
        applied = np.fft.ifft2(kinetic*np.fft.fft2(psi)).real + (pot + n_relative*psi**2)*psi
        chemical = np.mean(psi*applied)
        residual = applied-chemical*psi
        if np.max(abs(residual)) < 3e-12:
            break
        psi -= np.fft.ifft2(0.25*np.fft.fft2(residual)/(1+0.25*kinetic)).real
        psi /= np.sqrt(np.mean(psi**2))
    else:
        raise RuntimeError("static cell failed to converge")
    return psi, pot, chemical, reciprocal, recoil, wave


def operators(psi, pot, reciprocal, modes):
    grid = len(psi)
    ij = np.arange(-modes, modes+1)
    vectors = np.array(np.meshgrid(ij, ij, indexing="ij")).reshape(2, -1).T
    delta = (vectors[:, None, :] - vectors[None, :, :]) % grid
    coeff = np.fft.fft2(psi**2)/grid**2
    dens = coeff[delta[:, :, 0], delta[:, :, 1]]
    vcoeff = np.fft.fft2(pot)/grid**2
    vmat = vcoeff[delta[:, :, 0], delta[:, :, 1]]
    phi = (np.fft.fft2(psi)/grid**2)[vectors[:, 0], vectors[:, 1]]
    return vectors @ reciprocal, dens, vmat, phi


def stiffness(r, dens):
    center = len(r)//2
    keep = np.arange(len(r)) != center
    current = r[keep]*dens[keep, center, None]
    lap = (r @ r.T * dens)[np.ix_(keep, keep)]
    return np.eye(2)-(current.conj().T @ np.linalg.solve(lap, current)).real


def spectrum(r, dens, pot, phi, chemical, recoil, q):
    a = np.diag(recoil*np.sum((r+q)**2, axis=1) - chemical) + pot + dens
    val, vec = np.linalg.eigh(a)
    assert min(val) > 0
    ahalf = (vec*np.sqrt(val)) @ vec.conj().T
    m = ahalf @ (a+2*dens) @ ahalf
    e2, states = np.linalg.eigh(m)
    assert min(e2) > 0
    freq = np.sqrt(e2)
    fractions = abs(states.conj().T @ (ahalf @ phi))**2 / (recoil*(q@q))
    assert abs(sum(fractions)-1) < 2e-6
    return freq, fractions


def run():
    d = json.loads((HERE/"inputs.json").read_bytes())
    t = d["triangle"]
    psi, pot, mu, metric, er, k0 = cell(d)
    r, dens, vmat, phi = operators(psi, pot, metric, 7)
    f = stiffness(r, dens)
    r4, dens4, _, _ = operators(psi, pot, metric, 4)
    assert np.max(abs(stiffness(r4, dens4)-f)) < 1e-4
    psi_i, pot_i, _, metric_i, _, _ = cell(d, ideal=True)
    r_i, rho_i, _, _ = operators(psi_i, pot_i, metric_i, 5)
    tensor_i = stiffness(r_i, rho_i)
    assert np.max(abs(tensor_i - np.eye(2)*np.mean(np.diag(tensor_i)))) < 1e-6
    comp, u_comp = t["static_displacement_per_acceleration_s2"]
    nu_obs, u_nu = t["dynamical_frequency_Hz"]
    box = t["box_um"]*1e-6
    mu_J = t["mu0_over_kB_nK"]*t["kB_J_K"]*1e-9
    velocity_unit = np.sqrt(mu_J/t["mass_kg"])
    # V and optical period stay fixed while varying particle density.
    eps = 0.0001
    chemical_plus = cell(d, n_relative=1+eps)[2]
    chemical_minus = cell(d, n_relative=1-eps)[2]
    inv_comp = (chemical_plus-chemical_minus)/(2*eps)
    pred_compliance = box**2/(12*velocity_unit**2*inv_comp)
    freq_h = np.sqrt(f[1, 1]*inv_comp)*velocity_unit/(2*box)
    conditional_freq = math.sqrt(f[1, 1]/(48*comp))
    doublet = f.copy()
    doublet[0, 1] = doublet[1, 0] = 8*f[0, 1]/math.pi**2
    box_values, box_basis = np.linalg.eigh(doublet)
    state_freq, weights = spectrum(r, dens, vmat, phi, mu, er, np.array([0, np.pi/(box*k0)]))
    hz = state_freq*mu_J/(2*np.pi*t["hbar_Js"])
    dominant = int(np.argmax(weights[1:]))+1
    _, smaller_q_weights = spectrum(r, dens, vmat, phi, mu, er, np.array([0, np.pi/(4*box*k0)]))
    assert abs(smaller_q_weights[0]-f[1, 1]) < 0.00012
    # Exact ideal-lattice symmetry is a control; independent 5% depth scan is a design sensitivity.
    depth_variations = {}
    for amount in (0.95, 1.05):
        ps, vs, _, rs, _, _ = cell(d, depth_scale=amount)
        rr, dd, _, _ = operators(ps, vs, rs, 5)
        depth_variations[str(amount)] = math.sqrt(stiffness(rr, dd)[1, 1]/(48*comp))
    sx, ux = d["stripe"]["frequency_x_Hz"]
    sy, uy = d["stripe"]["frequency_y_Hz"]
    fx = (sx/sy)**2
    # Transverse component of mass flow in response to a 45-degree motion of the sinusoidal potential.
    return {"triangle_static": {"fxx": f[0,0], "fxy": f[0,1], "fyy": f[1,1],
            "ideal_triangle_fyy": tensor_i[1,1], "min_density_over_mean": np.min(psi**2),
            "max_density_over_mean": np.max(psi**2), "n_dmu_dn_over_mu0": inv_comp,
            "co_motion_response_per_atom_in_y_over_m_v": 1-f[1,1]},
            "triangle_holdouts": {"pred_static_compliance_micro_s2": 1e6*pred_compliance,
            "measured_static_compliance_micro_s2": 1e6*comp, "static_model_hydro_pred_Hz": freq_h,
            "static_compliance_calibrated_freq_Hz": conditional_freq,
            "ideal_shape_static_calibrated_Hz": math.sqrt(tensor_i[1,1]/(48*comp)),
            "lower_box_doublet_Hz_leading_anisotropy": math.sqrt(box_values[0]/(48*comp)),
            "upper_box_doublet_Hz_leading_anisotropy": math.sqrt(box_values[1]/(48*comp)),
            "upper_box_mode_y_weight": box_basis[1,1]**2,
            "u_from_static_compliance_alone_Hz": .5*conditional_freq*u_comp/comp,
            "dynamic_measured_Hz": nu_obs, "u_measured_Hz": u_nu,
            "pred_Hz_for_declared_depth_variations": depth_variations,
            "reconstruct_f_from_measured_compliance_and_freq": 48*comp*nu_obs**2,
            "u_reconstructed_f": 48*comp*nu_obs**2*math.hypot(u_comp/comp, 2*u_nu/nu_obs)},
            "finite_q_Bragg_prediction": {"traveling_q_y_per_um": np.pi/box/1e6,
            "phonon_Hz": hz[0], "phonon_fsum_fraction": weights[0],
            "quarter_q_phonon_fsum_fraction": smaller_q_weights[0],
            "gapped_fsum_fraction": np.sum(weights[1:]), "dominant_gapped_Hz": hz[dominant],
            "dominant_gapped_fsum_fraction": weights[dominant], "total_fraction": sum(weights)},
            "stripe_cross_check": {"acoustic_fx": fx, "u_fx_uncorrelated": 2*fx*math.hypot(ux/sx, uy/sy),
            "co_motion_fraction_x": 1-fx, "transverse_flow_over_rigid_for_45deg_v_eperp_minusx_plusy": -(1-fx)/2}}


def rounded(x):
    return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else round(float(x), 7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(run())
    target = HERE/"results.json"
    if args.check:
        assert result == json.loads(target.read_bytes())
        print("3190 checked")
    else:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
