"""Three occupied addresses, equilibrium stress probes, and a measured weak-decay odds ratio."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


def rounded(value):
    x = round(float(np.real(value)), 11)
    return 0. if not x else x


def matter(config, root_check):
    original = runpy.run_path(str(HERE / root_check))
    leaves, _, _ = original["prepared_leaf_pairs"](1)
    pair = original["block"](leaves, 1)
    q = np.linalg.norm(pair)**2
    close(q, 3/8)
    close(pair, pair[0, 0]*np.eye(3))
    shift = np.roll(np.eye(3), 1, axis=0)
    beta = config["beta"]
    eps_h = config["norm_error_H_in_hopping_units"]
    eps_t = config["clock_error_in_inverse_hopping_units"]
    theta = np.pi*config["loop_phase_magnitude_over_pi"]/3
    t = 2*np.pi/(3*np.sqrt(3))
    ones = np.eye(3)
    static = []
    traces = []
    end = []
    for sign in (1, -1):
        link = np.exp(1j*sign*theta)
        h0 = config["onsite_energy"]*ones + link*shift + link.conjugate()*shift.T
        # A real on-site perturbation and a material strain changing one bond
        # magnitude. In each model the same named forces are used.
        force1 = np.diag([1., -.2, .4])
        bond = np.zeros((3, 3), complex)
        bond[1, 0] = link
        force2 = bond + bond.conj().T
        x, y = config["source_knobs"]
        h = h0 + x*force1 + y*force2
        vals, vecs = np.linalg.eigh(h)
        weights = np.exp(-beta*vals)
        z = weights.sum()
        rho = (vecs*(weights/z)) @ vecs.conj().T
        accepted = (vecs*np.exp(-beta*(vals-config["acceptance_energy_floor"])/2)) @ vecs.conj().T @ pair
        raw = np.linalg.norm(accepted)**2
        close(raw, q*z*np.exp(beta*config["acceptance_energy_floor"])/3)
        close(accepted@accepted.conj().T/raw, rho)
        static.append([rounded(x) for x in [z, np.trace(rho@h), -np.trace(rho@force1),
                                              -np.trace(rho@force2), raw]])
        vals0, u = np.linalg.eigh(h0)
        close(vals0, 3+np.sqrt(3)*np.array([-1,0,1]))
        evo = (u*np.exp(-1j*t*vals0)) @ u.conj().T
        delivered = evo @ pair
        freq = abs(delivered)**2 / q
        target = shift.T if sign == 1 else shift
        close(freq, target/3)
        close(freq.sum(axis=0), np.ones(3)/3)
        close(freq.sum(axis=1), np.ones(3)/3)
        trac = np.linalg.det(h0-3*ones)
        close(trac, 0.)
        traces.append(rho)
        end.append({"sign":sign, "destination_given_partner_address_0": int(np.argmax(freq[:,0])),
                    "all_three_conditional_direction_hits": rounded(np.sum(freq*target)),
                    "raw_joint_partner_0_target_from_one_root": rounded(q*max(freq[:,0]))})
    close(static[0],static[1])
    close(traces[0],traces[1].conj())
    bound = (t+eps_t)*eps_h+eps_t*np.sqrt(3)
    return {"beta":beta,"perturbed_static_Z_mean_energy_two_forces_raw_filter":static[0],
            "direction_t_in_hbar_over_hopping":rounded(t), "held_out_address_pairs":end,
            "clock_and_generator_error_unitary_upper":rounded(bound),
            "worst_axis_correct_probability_lower_given_source_accepted":rounded(1-bound**2)}


def odds(x):
    return (1+x)/(1-x)


def data_test(data, branching_data):
    f, g = (data[k] for k in ("three_pi", "pi_KK"))
    raw = odds(f[0])/odds(g[0])
    ratio = raw*g[2]/f[2]
    printed = odds(f[4])/odds(g[4])
    raw_box = []
    published_box = []
    for d in (-1, 1):
        raw_box.append(odds(f[0]+d*2*f[1])/odds(g[0]-d*2*g[1]) *
                       (g[2]+d*2*g[3])/(f[2]-d*2*f[3]))
        published_box.append(odds(f[4]+d*2*sum(f[5:])) /
                             odds(g[4]-d*2*sum(g[5:])))
    assert 1 < min(raw_box) < ratio < max(raw_box)
    assert 1 < min(published_box) < printed < max(published_box)
    assert abs(np.log(ratio/printed)) < .001
    for production_odds in (.8, 1., 1.3):
        close((production_odds*odds(f[4]))/(production_odds*odds(g[4])), printed)
    close(odds(-f[4])/odds(-g[4]), 1/printed)
    weight = branching_data[0]
    width = 2 * sum(branching_data[1:])
    f_error, g_error = (2*sum(row[5:]) for row in (f, g))
    net_min = f[4]-f_error + (weight+width)*(g[4]-g_error)
    net_max = f[4]+f_error + (weight-width)*(g[4]+g_error)
    assert weight > width > 0 and g[4]+g_error < 0
    assert 0 < net_min < f[4]+weight*g[4] < net_max
    return {"two_channel_compensation_with_run_I_width_and_run_II_asymmetry":{
                "predicted_three_pi_asymmetry_if_closed":rounded(-weight*g[4]),
                "held_out_three_pi_asymmetry":f[4],
                "net_width_difference_in_twice_mean_three_pi_width":rounded(f[4]+weight*g[4]),
                "net_width_twice_marginal_sum_rectangle":[rounded(net_min), rounded(net_max)]},
            "raw_yield_double_odds_before_efficiency":rounded(raw),
            "raw_with_table_I_efficiency":rounded(ratio),
            "inverse_of_observed_central_for_conjugate_comparison":rounded(1/ratio),
            "from_published_CP_asymmetries_same_data":rounded(printed),
            "table_I_twice_listed_marginal_rectangle":list(map(rounded,raw_box)),
            "published_two_sum_of_all_quoted_widths_rectangle":list(map(rounded,published_box)),
            "minimum_residual_differential_log_odds_to_erase_sign_in_second_rectangle":
                rounded(np.log(published_box[0]))}


def calculate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    return {"original_root_material": matter(cfg["finite_material"], cfg["root_source"]),
            "lhcb_charged_B_same_parent": data_test(cfg["lhcb"]["table_I_and_section_VI"],
                    cfg["lhcb"]["run_I_branching_fraction"]["table_7_pi_KK_over_three_pi_central_stat_sys"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    answer=calculate()
    output=json.dumps(answer, indent=2, ensure_ascii=False)+"\n"
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == answer
    else:
        path.write_text(output, encoding="utf8")
    print("2025",hashlib.sha256(output.encode()).hexdigest()[:12])
