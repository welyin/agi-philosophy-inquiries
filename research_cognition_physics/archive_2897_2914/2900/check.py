"""Reweight one equilibrium pair of heat receipts, with independent field readout."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TRITS = np.array([-1., 0., 1.])


def read(path):
    return path.read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def controls(x, r, step):
    mapping = ({(1, 0): (0, 1), (0, 1): (1, 0)} if step == 1 else
               {(1, 1): (0, 2), (0, 2): (1, 1)})
    return mapping.get((x, r), (x, r))


def trace_receipts(p, population, high_excited, t1, high_gate):
    """Explicit adjacent partial exchanges, including the initial and final low bit."""
    joint = np.zeros((2, 2, 3))
    for r, i, j in itertools.product(range(3), range(2), range(2)):
        initial = population[r] * (p if i else 1-p) * (high_excited if j else 1-high_excited)
        for first, q1 in [(False, 1-t1), (True, t1)]:
            ii, mid = controls(i, r, 1) if first else (i, r)
            t2 = high_gate(i)
            for second, q2 in [(False, 1-t2), (True, t2)]:
                jj, _ = controls(j, mid, 2) if second else (j, mid)
                joint[i, ii, jj-j+1] += initial*q1*q2
    return joint


def heat_table(joint):
    result = np.zeros((3, 3))
    for i, ii in itertools.product(range(2), repeat=2):
        result[ii-i+1] += joint[i, ii]
    return result


def predict(table, p0, p):
    return (1-(p-p0)/(p0*(1-p0))*TRITS) @ table


def predict_from_private_preparation(joint, p):
    initial_and_high = joint.sum(axis=1)
    conditional = initial_and_high/initial_and_high.sum(axis=1, keepdims=True)
    return np.array([1-p, p]) @ conditional


def covariance(ys, gap, visibility):
    distances = np.abs(TRITS[:, None]-TRITS)
    return gap*visibility/2 * float(ys @ distances @ ys)


def calculate():
    cfg = load(HERE/"inputs.json")
    setup = load(HERE/cfg["thermal_setup"])
    old_heat = load(HERE/cfg["thermal_results"])
    old_field = load(HERE/cfg["reference_and_field_outputs"])
    field_path = HERE/cfg["field_inputs"]
    field_config = load(field_path)
    field_meter = load(field_path.parent/field_config["area_read"])
    gap = load(field_path.parent/field_config["high_gap_calibration"])["rest_gap"]
    visibility = field_meter["idle_and_on_X_means"][0]*math.sin(field_meter["overlap"])
    assert abs(visibility-old_field["regional_branch_read_response"]) < 1e-12
    p0 = setup["preparations"]["matched"]
    beta = -math.log(setup["low_reference_ratio"])/setup["low_gap"]
    levels = np.array([0., setup["low_gap"], setup["low_gap"]+gap])
    population = np.exp(-beta*levels)
    population /= population.sum()
    high = 1/(1+math.exp(beta*gap))
    table = np.array(old_field["cases"]["matched"]["joint_low_high_trits"])
    assert np.allclose(table, np.array(old_heat["cases"]["matched"]["joint_low_by_high"]),
                       atol=6e-11, rtol=0)
    cell = cfg["calibration_one_cell_sampling_halfwidth"]
    failure = cfg["calibration_failure_probability"]
    length = math.ceil(math.log(18/failure)/(2*cell**2))
    table_error = 9*cell + 2*cfg["calibration_total_variation"]
    rows = {}
    for name, p in setup["preparations"].items():
        ys = predict(table, p0, p)
        assert min(ys) >= 0 and abs(sum(ys)-1) < 1e-13
        q = gap*float(ys @ TRITS)
        cov = covariance(ys, gap, visibility)
        assert abs(q-old_heat["cases"][name]["Q_high"]) < 6e-11
        if name in old_field["cases"]:
            old = old_field["cases"][name]
            assert np.allclose(ys, old["high_prob_release_idle_absorb"], atol=1e-13)
            assert abs(cov-old["covariance_heat_with_N_L_minus_D"]) < 1e-13
        factor = abs((p-p0)/(p0*(1-p0)))
        transformed_error = (1+factor)*table_error
        # Projection of the signed empirical distribution onto the probability simplex in L1.
        # The distance to the true distribution may increase by at most a factor of two.
        law_error = 2*transformed_error + 2*cfg["holdout_preparation_probability_tolerance"]
        rows[name] = dict(p=p, high_distribution=ys.tolist(), mean_heat=q,
                          covariance_linked=cov, covariance_disconnected=0,
                          law_l1_error=law_error, mean_heat_error=gap*law_error,
                          linked_covariance_error=gap*(visibility*law_error+
                                                       cfg["pointer_visibility_tolerance"]))
    t1, t2 = cfg["validation_transmission_probabilities"]
    p = setup["preparations"]["positive_temperature_hot"]
    complete_partial = trace_receipts(p0, population, high, t1, lambda _: t2)
    partial_eq = heat_table(complete_partial)
    partial_hot = trace_receipts(p, population, high, t1, lambda _: t2).sum(axis=(0, 1))
    assert np.allclose(predict(partial_eq, p0, p), partial_hot, rtol=0, atol=2e-15)
    assert np.allclose(predict_from_private_preparation(complete_partial, p), partial_hot,
                       rtol=0, atol=2e-15)
    matching = {}
    observations = {}
    for name, gate in [("constant", lambda _: p0), ("controlled_by_low_input", lambda i: i)]:
        eq = trace_receipts(p0, population, high, 0, gate)
        actual = trace_receipts(p, population, high, 0, gate).sum(axis=(0, 1))
        matched = heat_table(eq)
        matching[name] = matched
        correction = (np.arange(2)-p0) @ eq.sum(axis=0)
        naive = predict(matched, p0, p)
        assert np.allclose(naive+(p-p0)/(p0*(1-p0))*correction, actual, rtol=0, atol=2e-15)
        full_prediction = predict_from_private_preparation(eq, p)
        assert np.allclose(full_prediction, actual, rtol=0, atol=2e-15)
        assert np.allclose(naive, actual, rtol=0, atol=2e-15) == np.allclose(
            correction, 0, rtol=0, atol=2e-15)
        observations[name] = dict(hot_distribution=actual.tolist(), linked_covariance=covariance(actual,gap,visibility),
                                  mean_heat=gap*float(actual @ TRITS), residual_by_trit=correction.tolist(),
                                  prediction_with_private_initial_bit=full_prediction.tolist())
    assert np.allclose(matching["constant"], matching["controlled_by_low_input"], atol=1e-15, rtol=0)
    sep = abs(observations["constant"]["linked_covariance"]-observations["controlled_by_low_input"]["linked_covariance"])
    assert sep > .01
    return dict(calibration_trials=length, calibration_joint_l1_bound=table_error,
                matched_low_mean=float(TRITS @ table.sum(axis=1)), regional_visibility=visibility,
                high_gap=gap, nominal_predictions=rows, partial_contact=dict(
                    calibration=partial_eq.tolist(), hot_distribution=partial_hot.tolist(),
                    hot_heat=gap*float(partial_hot@TRITS), hot_covariance=covariance(partial_hot,gap,visibility)),
                hidden_control=dict(shared_calibration=matching["constant"].tolist(),
                                    hot_holdouts=observations, covariance_separation=sep))


def same(actual, frozen):
    if isinstance(actual, dict):
        return actual.keys() == frozen.keys() and all(same(value, frozen[key]) for key, value in actual.items())
    return np.allclose(actual, frozen, rtol=3e-13, atol=3e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    target = HERE/"results.json"
    if parser.parse_args().check:
        if not same(result, load(target)):
            raise SystemExit("2900 results differ")
    else:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("2900 equilibrium transfer table, thermal and regional holdouts, hidden control checked")
