"""Finite-recoil three-row gate. Use registered spectroscopy, not a fitted transmission."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def transverse(j, q, mass, pin, direction, width, phase, time):
    kick = 2 * direction * q
    detuning = kick * (pin + kick / 2) / mass
    h = -j * (np.eye(width, k=1) + np.eye(width, k=-1))
    bare = np.zeros(width)
    if width == 3:
        bare[-1] = detuning
    h += np.diag(bare)
    e, u = np.linalg.eigh(h)
    state = np.zeros(width, dtype=complex)
    state[:2] = np.array([1, np.exp(1j * phase)]) / math.sqrt(2)
    amps = u.T @ state
    final = u @ (np.exp(-1j * time * e) * amps)
    probs = abs(final)**2
    interaction = h - np.diag(bare)
    turn_on = float(np.vdot(state, interaction @ state).real)
    turn_off = -float(np.vdot(final, interaction @ final).real)
    assert abs(probs.sum() - 1) < 2e-14
    assert abs(turn_on + turn_off - bare @ probs) < 2e-14
    # Explicit integration of the 2 -> 3 number current, independent of the terminal reading.
    if width == 3:
        nodes, weights = np.polynomial.legendre.leggauss(32)
        paths = u @ (np.exp(-1j * e[:, None] * time * (nodes + 1) / 2) * amps[:, None])
        integrated = j * time * np.dot(weights, np.imag(paths[1].conj() * paths[2]))
        assert abs(integrated - probs[2]) < 3e-14
    else:
        p2 = (1 + math.sin(phase) * math.sin(2 * j * time)) / 2
        assert abs(p2 - probs[1]) < 2e-14
    return e, probs, turn_on, turn_off, bare


def calculate(cfg):
    upstream = read(cfg["feeder_receipt"])["baseline"][str(cfg["feeder_layers"])]
    setup = read(cfg["feeder_settings"])
    bond = read(cfg["single_bond_coupons"])
    source = read(cfg["recoil_calibration"])
    j = math.sqrt(bond["single_bond_half_gap_at_l_over_a_0p9"] *
                  bond["single_bond_half_gap_at_l_over_a_1p1"])
    unit = 2 * math.pi / source["length"]
    q = unit * source["mode"]
    nplus, nminus = cfg["optical_occupations"]
    micro = j / math.sqrt(nplus * (nminus + 1))
    feeder = upstream["endpoint_probability"]
    gap = setup["label_gap"]
    betas = setup["preparation_betas"]
    hot, cold = [1 / (1 + math.exp(gap * beta)) for beta in betas]
    heat = gap * (hot - cold)
    assert abs(feeder * heat - upstream["receiving_sink_heat"]) < 1e-14
    phase = math.pi * cfg["prepared_relative_phase_over_pi"]
    db, dg = setup["beta_error"], setup["thermal_gap_error"]
    heat_error = dg + (gap + dg) * sum(((gap + dg) * db + beta * dg) / 4 for beta in betas)
    sampling = math.sqrt(math.log(2 * cfg["simultaneous_receipts"] / cfg["family_failure"]) /
                         (2 * cfg["shots_each"]))
    rows = {}
    for frac in cfg["times_in_pi_over_sqrt2J"]:
        time = frac * math.pi / (math.sqrt(2) * j)
        cases = {}
        for width, index, sign in [(2, 0, 1), (3, 0, 1), (3, 0, -1),
                                  (3, cfg["moving_momentum_index"], 1),
                                  (3, cfg["moving_momentum_index"], -1)]:
            e, probs, on, off, bare = transverse(j, q, source["support_mass"], index * unit,
                                                sign, width, phase, time)
            pn = feeder * probs
            p3 = float(pn[2]) if width == 3 else 0.
            kick = sign * 2 * q
            propagated = 2 * (cfg["conditional_internal_preparation_trace_error"] +
                              time * cfg["whole_active_generator_residual"] +
                              max(abs(e)) * cfg["window_time_error"])
            model_uncertainty = (upstream["probability_halfwidth"] +
                                 (feeder + upstream["probability_halfwidth"]) * propagated)
            prob_hw = model_uncertainty + sampling + cfg["independent_all_run_port_bias"]
            # Energy receipt is in [-gap,+gap]. Any probability factor multiplying
            # the temperature calibration error can be bounded by feeder+feeder error.
            heat_hw = (heat * model_uncertainty + (feeder + upstream["probability_halfwidth"]) * heat_error +
                       2 * (gap + dg) * sampling + cfg["all_run_heat_receipt_bias"])
            mom_hw = (abs(kick) * (model_uncertainty + sampling) +
                      2 * cfg["single_photon_recoil_error"] + cfg["momentum_mean_meter_and_unexpected_tail_error"])
            cases[f"rows{width}_p{index}_sign{sign:+}"] = dict(
                eigenvalues=e.tolist(), effective_row3_detuning=float(bare[-1]),
                probabilities_conditional=probs.tolist(), probabilities_all_launches=pn.tolist(),
                local_cold_heat=(pn * heat).tolist(), third_row_mean_flux_during_hold=p3 * heat / time,
                signed_support_impulse=p3 * kick, net_light_momentum_change=-p3 * kick,
                extra_stimulated_mode_quanta=p3, mean_control_on=feeder * on, mean_control_off=feeder * off,
                net_switch_work=float(pn @ bare), cov_impulse_and_third_cold_heat=kick * heat * p3 * (1 - p3),
                port_probability_halfwidth=prob_hw, single_cold_heat_halfwidth=heat_hw,
                momentum_mean_halfwidth=mom_hw)
        plus, minus = cases["rows3_p0_sign+1"], cases["rows3_p0_sign-1"]
        assert plus["eigenvalues"] == minus["eigenvalues"] and plus["local_cold_heat"] == minus["local_cold_heat"]
        assert abs(plus["signed_support_impulse"]) > plus["momentum_mean_halfwidth"]
        narrow = cases["rows2_p0_sign+1"]
        assert abs(narrow["local_cold_heat"][1] - plus["local_cold_heat"][1]) > (
            narrow["single_cold_heat_halfwidth"] + plus["single_cold_heat_halfwidth"])
        a, b = cases[f"rows3_p{cfg['moving_momentum_index']}_sign+1"], cases[f"rows3_p{cfg['moving_momentum_index']}_sign-1"]
        assert abs(a["local_cold_heat"][1] - b["local_cold_heat"][1]) > (
            a["single_cold_heat_halfwidth"] + b["single_cold_heat_halfwidth"])
        rows[str(frac)] = {"hold_time": time, "cases": cases}
    return dict(hopping=j, elementary_raman_coupling=micro, recoil_per_transferred_photon_pair=2*q,
                all_run_feeder_weight=feeder, energy_per_occupied_cold_sink=heat, finite_cases=rows)


def check_values(new, old):
    if isinstance(new, dict):
        assert new.keys() == old.keys()
        for key in new:
            check_values(new[key], old[key])
    else:
        np.testing.assert_allclose(new, old, atol=3e-13, rtol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read("inputs.json"))
    if args.write:
        (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        check_values(result, read("results.json"))
        print("2959: matched transverse thermal apertures, source impulse and switch work verified")
