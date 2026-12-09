"""Public receipts and repeat-use tests on the dual-rail routes of round 2778."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def keep_probabilities(kraus, bases):
    """Count successes times correct outgoing signs using trace-decreasing maps."""
    correct = []
    for axis in bases:
        _, vecs = np.linalg.eigh(axis)
        correct.append(sum(abs(v.conj() @ op @ v)**2
                           for v in vecs.T for op in kraus)/2)
    success = sum(np.linalg.norm(op)**2 for op in kraus)/2
    return float(success), np.array(correct)


def parity_score(n, policy, theta, success):
    terms = []
    signatures = list(itertools.product((-1,1), repeat=n))
    if policy == "one_reused":
        signatures = [(-1,)*n, (1,)*n]
    elif policy == "four_even" and n == 4:
        signatures = [row for row in signatures if math.prod(row)==1]
    for row in signatures:
        phi = theta * sum(row)
        terms.append(abs((1+np.exp(1j*phi))/2)**2)
    return success**n * float(np.mean(terms))


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["blind_dispatch"])
    setup = read(cfg["blind_setup"])
    station = setup["settings"].index(cfg["target"])
    success = old["joint_scores_by_hidden_setting"][station]["correct_wiring"]
    wrong = old["joint_scores_by_hidden_setting"][station]["crossed_wiring"]
    assert math.isclose(success+wrong, 1, abs_tol=1e-14)
    assert success >= old["min_joint_score"] and wrong <= old["crossed_wiring_joint_score_ceiling"]
    identity = np.eye(2)
    x = np.array([[0,1],[1,0]], complex)
    y = np.array([[0,-1j],[1j,0]])
    z = np.diag([1.,-1.])
    axes = [x,y,z]
    conditional = np.array(cfg["correct_given_axes_XYZ"])
    weight_i = (conditional.sum()-1)/2
    weights = np.r_[weight_i, conditional-weight_i]
    assert np.min(weights) >= 0 and math.isclose(weights.sum(),1)
    kraus = [math.sqrt(success*w)*op for w,op in zip(weights,[identity,*axes])]
    s, g = keep_probabilities(kraus, axes)
    bell_mass = sum(abs(np.trace(op)/2)**2 for op in kraus)
    two_bounds = [max(0,g[0]+g[2]-s), min(g[0],g[2])]
    assert math.isclose((sum(g)-s)/2, bell_mass)
    for i_mass in two_bounds:
        pi = [i_mass,g[0]-i_mass,s-g[0]-g[2]+i_mass,g[2]-i_mass]
        assert min(pi) >= -1e-15
        trial = [math.sqrt(max(0,w))*op for w,op in zip(pi,[identity,*axes])]
        ss,gg = keep_probabilities(trial,axes)
        np.testing.assert_allclose([ss,*gg[[0,2]]], [s,*g[[0,2]]],atol=1e-15)

    p = cfg["single_Z_error_probability"]
    theta = 2*math.asin(math.sqrt(p))
    unitary = math.cos(theta/2)*identity - 1j*math.sin(theta/2)*z
    _, coherent_receipts = keep_probabilities([unitary],axes)
    _, stochastic_receipts = keep_probabilities([math.sqrt(1-p)*identity,math.sqrt(p)*z],axes)
    np.testing.assert_allclose(coherent_receipts,stochastic_receipts,atol=1e-15)
    keys = {}
    for n in cfg["key_windows"]:
        scores = {policy:parity_score(n,policy,theta,success)
                  for policy in ("fresh","one_reused","four_even")}
        np.testing.assert_allclose(scores["fresh"],success**n*(1+math.cos(theta)**n)/2)
        np.testing.assert_allclose(scores["one_reused"],success**n*math.cos(n*theta/2)**2)
        keys[str(n)] = scores
    exact_four_gap = success**4*math.sin(theta)**4/2
    np.testing.assert_allclose(keys["4"]["four_even"]-keys["4"]["fresh"],exact_four_gap,
                               rtol=1e-12)
    # A shared material phase flip on both rails commutes with every mask
    # as a channel and preserves the two-load Bell vector on both branches.
    bell = np.array([1,0,0,1])/math.sqrt(2)
    shared_error_score = success**2*sum(w*abs(bell @ np.kron(op,op) @ bell)**2
                                         for w,op in [(1-p,identity),(p,z)])
    np.testing.assert_allclose(shared_error_score, success**2)
    eta = cfg["key_disclosure_probability"]
    # Independent starts for six one-axis sign menus and two held-out pair menus.
    # Each bounded joint-pass indicator has range [0,1].
    eps = cfg["per_menu_cell_halfwidth"]
    ncal = math.ceil(math.log(2*8/cfg["total_failure_probability"])/(2*eps**2))
    return {"original_echo_centres":old["sixth_corrected_half_echo"],
            "one_way_payload_slots":old["one_way_payload_transfer_ticks"],
            "s_correct_nominal":success, "s_correct_certified_minimum":old["min_joint_score"],
            "example_joint_single_arm_scores_XYZ":g.tolist(),
            "two_axis_bell_bounds":two_bounds,"three_axis_joint_bell_probability":bell_mass,
            "channel_conditional_weights_IXYZ":weights.tolist(),
            "single_coherent_or_stochastic_axis_scores":coherent_receipts.tolist(),
            "conditional_half_diamond_private_key":p,"conditional_half_diamond_open_key":math.sqrt(p),
            "conditional_half_diamond_limited_key":(1-eta)*p+eta*math.sqrt(p),
            "same_target_qualified_GHZ_scores":keys,"fourth_order_gap":exact_four_gap,
            "two_independent_keys_shared_Z_error_joint_bell":shared_error_score,
            "eight_indicators_starts_each_hoeffding":ncal}


def verify(current, old):
    if isinstance(current, dict):
        assert current.keys() == old.keys()
        for key in current:
            verify(current[key],old[key])
    else:
        np.testing.assert_allclose(current,old,atol=5e-15,rtol=3e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = calculate()
    if parser.parse_args().check:
        verify(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",
                                        encoding="utf8")
    print("2902 end-to-end flagged delivery, partner and repeated-use receipts checked")
