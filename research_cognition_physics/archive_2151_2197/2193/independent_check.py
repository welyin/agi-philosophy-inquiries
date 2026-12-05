"""Re-use the two spent donor cells to test the same pair after true net-heat records."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import numpy as np


HERE = Path(__file__).resolve().parent
P = 1/5


def mix(exchange_probability):
    u = np.eye(4, dtype=complex)
    keep, move = np.sqrt(1-exchange_probability), -1j*np.sqrt(exchange_probability)
    u[1:3, 1:3] = [[keep, move], [move, keep]]
    return u


def local_maps(save_initial_energy):
    # Degrees of freedom are donor C, sample A, calorimeter B.
    motion = np.kron(np.eye(2), mix(1/2)) @ np.kron(mix(1/6), np.eye(2))
    maps = defaultdict(list)
    for ai, prior in enumerate([1-P, P]):
        for co in (0, 1):
            for af in (0, 1):
                cuts = defaultdict(lambda: np.zeros((2, 2), complex))
                for bi in (0, 1):
                    for bf in (0, 1):
                        delta = bf-bi
                        key = (delta, bi if save_initial_energy else None)
                        cuts[key][bf, bi] = np.sqrt(prior)*motion[4*co+2*af+bf,4+2*ai+bi]
                for (delta, unused_initial), k in cuts.items():
                    if np.any(abs(k)>1e-15):
                        maps[co, delta].append(k)
    return maps


def experiment(coherence, save_initial_energy, relay_visibility=1):
    rho = np.diag(np.kron([1-P,P], [1-P,P])).astype(complex)
    rho[1,2], rho[2,1] = coherence, np.conjugate(coherence)
    assert min(np.linalg.eigvalsh(rho)) > -1e-13
    maps = local_maps(save_initial_energy)
    # Expectation of X_exchange at both sites, traced against a one-mark split donor.
    local_exchange = np.zeros((4, 4))
    local_exchange[1,2] = local_exchange[2,1] = 1
    measure = np.kron(local_exchange, local_exchange)
    meter = np.zeros((4, 4), complex)
    meter[1,1] = meter[2,2] = .5
    meter[1,2] = meter[2,1] = relay_visibility/2
    heat = np.zeros((3, 3))
    mark_rate = signal = on_moves = 0.
    for (lc, lq), left_maps in maps.items():
        for (rc, rq), right_maps in maps.items():
            post = np.zeros_like(rho)
            for left in left_maps:
                for right in right_maps:
                    joint = np.kron(left, right)
                    post += joint@rho@joint.conj().T
            weight = np.trace(post).real
            heat[lq+1, rq+1] += weight
            if lc == rc:
                continue
            # A measured nonempty donor and a measured empty donor are mixed
            # with the calibrated relative sign regardless of which was first.
            mark_rate += weight
            routed = np.kron(post,meter).reshape((2,)*8)
            ordered = routed.transpose(0,2,1,3,4,6,5,7).reshape(16,16)
            val = np.trace(measure@ordered).real
            signal += val
            if lq or rq:
                on_moves += abs(val)
    assert np.isclose(np.sum(heat),1) and on_moves < 1e-13
    return heat, mark_rate, signal


def compute():
    base, ready, flat = experiment(0,False)
    records, prob, signal = experiment(4/25,False)
    measured, _, lost = experiment(4/25,True)
    _, _, obscured = experiment(4/25,False,.6)
    np.testing.assert_allclose(base, records)
    np.testing.assert_allclose(measured, records)
    assert np.isclose(prob, ready) and np.isclose(ready, 52/225)
    assert np.isclose(signal,104/5625) and np.isclose(signal/ready,2/25)
    assert abs(flat)+abs(lost)<1e-13 and np.isclose(obscured,.6*signal)
    tier = json.loads((HERE.parent/"2192/results.json").read_bytes())["source_abs_imbalance_0_1_2_3_all_ready"][1]
    return {"heat_table_rows_columns_minus_zero_plus":np.round(records,10).tolist(),
            "d1_donor_reuse_probability":round(ready,10),
            "d1_joint_signed_mean_full_history_or_product":0,
            "d1_joint_signed_mean_only_changes":round(signal,10),
            "joint_signed_mean_given_d1_and_donor_pair":round(signal/ready,10),
            "all_original_prepared_signed_mean":round(tier*signal,10),
            "d1_signed_mean_with_60_percent_relay_visibility":round(obscured,10)}


if __name__ == "__main__":
    cli=ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=compute()
    if args.check:
        assert data==json.loads((HERE/"independent_results.json").read_bytes())
        print("2193 verified equal heat records, spent-donor interference and same-event record dependence")
    else:
        print(json.dumps(data,indent=2))
