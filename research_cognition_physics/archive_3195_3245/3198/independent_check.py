"""Magnetoelastic readouts of TlCuCl3 and a 16-state two-dimer pressure cycle."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")


def experiment():
    # Johannsen et al., PRL 95, 017205, text below Eqs. (2)-(4).
    gap = np.array([1.90, -1.80])
    exchange = np.array([.39, -.34])
    slope_peak = -.7*exchange
    product = gap + slope_peak
    return {"order_of_pressure_axes": ["normal_010", "normal_10minus2"],
            "dln_gap_per_GPa_from_phase_boundary": gap.tolist(),
            "reported_dln_J_per_GPa_conditional": exchange.tolist(),
            "implied_dln_peak_susceptibility_per_GPa": slope_peak.tolist(),
            "single_scale_dln_peak_per_GPa_fixed_moment": (-gap).tolist(),
            "dln_gap_times_peak_per_GPa": product.tolist(),
            "required_dln_moment_per_GPa_single_scale": (product/2).tolist(),
            "hydrostatic_dln_gap_Ehrenfest_sum": 1.90-1.80-3.70,
            "hydrostatic_dln_gap_direct_initial_slope_quoted_by_Lorenz": -4.0}


def dimers():
    up, down = np.eye(2)
    ud, du = np.kron(up, down), np.kron(down, up)
    s, t0 = (ud-du)/np.sqrt(2), (ud+du)/np.sqrt(2)
    tp, tm = np.kron(up, up), np.kron(down, down)
    a = np.kron(s, s)
    b = (np.kron(tp, tm) + np.kron(tm, tp) - np.kron(t0,t0))/np.sqrt(3)
    pair_triplet = np.eye(4)-np.outer(s,s)
    h0 = np.kron(pair_triplet,np.eye(4))+np.kron(np.eye(4),pair_triplet)
    identity = np.eye(16)
    spin_z = np.diag([.5, -.5])
    spin_x = np.array([[0., .5], [.5, 0.]])
    def total(site_op):
        result = np.zeros((16, 16))
        for slot in range(4):
            op = np.ones((1,1))
            for i in range(4):
                op = np.kron(op, site_op if i == slot else np.eye(2))
            result += op
        return result
    sz = total(spin_z)
    sx = total(spin_x)
    assert np.allclose(h0 @ a,0) and np.allclose(h0 @ b,2*b)
    theta, scale = math.pi/12, 1.02
    skew = np.outer(b,a)-np.outer(a,b)
    u = identity + math.sin(theta)*skew + (1-math.cos(theta))*skew @ skew
    assert np.allclose(u.T @ u, identity)
    assert np.allclose(u @ sx, sx @ u) and np.allclose(u @ sz, sz @ u)
    pulse_time = math.pi/(2*scale)
    data = {}
    for name, h in {"fixed_local_spin_basis": scale*h0,
                    "pressure_turned_local_exchanges": scale*u @ h0 @ u.T}.items():
        for field in [0., .39, 1.3]:
            assert np.allclose(np.linalg.eigvalsh(h-field*sz),
                               np.linalg.eigvalsh(scale*h0-field*sz))
        energies, states = np.linalg.eigh(h)
        coeff = states.conj().T @ a
        evolved = states @ (np.exp(-1j*energies*pulse_time)*coeff)
        data[name] = {
            "single_quench_excited_spectral_weight": float(abs(coeff[energies>1.5]).dot(
                                                            abs(coeff[energies>1.5]))),
            "return_pulse_joint_original_triplets": float(abs(b @ evolved)**2),
            "source_energy_delivered_in_J": float(np.vdot(evolved,h0 @ evolved).real)}
    actual = data["pressure_turned_local_exchanges"]
    assert np.isclose(actual["single_quench_excited_spectral_weight"], math.sin(theta)**2)
    assert np.isclose(actual["return_pulse_joint_original_triplets"], .25)
    assert np.isclose(actual["source_energy_delivered_in_J"], .5)
    return {"scale_on_hold": scale, "theta_on_hold_rad": theta,
            "hold_time_in_hbar_over_J": pulse_time, "two_controls": data}


def rounding(x):
    if isinstance(x, dict):
        return {k:rounding(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounding(v) for v in x]
    if isinstance(x, float):
        return 0. if abs(x)<1e-12 else float(f"{x:.10g}")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = rounding({"TlCuCl3": experiment(), "spin_cluster_not_data": dimers()})
    if parser.parse_args().check:
        assert json.loads(OUT.read_text(encoding="utf-8")) == result
        print("3198 independent check passed")
    else:
        OUT.write_text(json.dumps(result,indent=2) + "\n",encoding="utf-8")
