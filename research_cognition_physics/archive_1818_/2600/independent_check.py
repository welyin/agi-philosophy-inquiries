"""Recompute the published grating contrasts and test a separate finite-time protocol."""
import argparse
import hashlib
import json
import math
from pathlib import Path


OUTPUT = Path(__file__).with_name("independent_results.json")
# Xin Wang, dissertation, Tables 5.1, 5.3. Data order: ascending wavelength.
# theta, lambda_um, alpha_eta, sd_eta, alpha_kappa, sd_kappa, density_cm^-3.
ROWS = ((.376, 18.18, 1.010, .065, 2.329, .229, 4.59e11),
        (.381, 32.26, 1.149, .026, 3.348, .072, 3.58e11))


def solve_three(matrix, values):
    aug = [list(row) + [value] for row, value in zip(matrix, values)]
    for i in range(3):
        pivot = max(range(i, 3), key=lambda row: abs(aug[row][i]))
        aug[i], aug[pivot] = aug[pivot], aug[i]
        assert abs(aug[i][i]) > 1e-10
        aug[i] = [x / aug[i][i] for x in aug[i]]
        for row in range(3):
            if row != i:
                factor = aug[row][i]
                aug[row] = [x - factor*y for x, y in zip(aug[row], aug[i])]
    return [row[-1] for row in aug]


def seventh_record(samples, read_error):
    rows = [samples[i:i+3] for i in range(3)]
    recurrence = solve_three(rows, samples[3:6])
    inverse_columns = [solve_three(rows, [float(i == j) for i in range(3)])
                       for j in range(3)]
    inverse_norm = max(sum(abs(col[i]) for col in inverse_columns) for i in range(3))
    assert 3*inverse_norm*read_error < 1
    coeff_error = (inverse_norm*read_error*(1+sum(map(abs, recurrence)))
                   / (1-3*inverse_norm*read_error))
    direct_error = read_error*(1+sum(map(abs, recurrence)))
    prediction_error = direct_error+(sum(map(abs,samples[3:6]))+3*read_error)*coeff_error
    return sum(x*c for x, c in zip(samples[3:6], recurrence)), prediction_error


def integrate_memory(C, a, thermal, epsilon, tau, sample_dt):
    def derivative(state):
        n, v, temperature, stress = state
        return (v, -C*(n+temperature)-stress,
                epsilon*v-thermal*temperature, (a*v-stress)/tau)

    h = sample_dt / 400
    state = (1., 0., 0., 0.)
    values = [state[0]]
    for _ in range(6):
        for _ in range(400):
            k1 = derivative(state)
            k2 = derivative([x+h*d/2 for x, d in zip(state, k1)])
            k3 = derivative([x+h*d/2 for x, d in zip(state, k2)])
            k4 = derivative([x+h*d for x, d in zip(state, k3)])
            state = tuple(x+h*(p+2*q+2*r+s)/6
                          for x, p, q, r, s in zip(state, k1, k2, k3, k4))
        values.append(state[0])
    return values


def run():
    short, long = ROWS
    delta_power = long[0]**1.5 - short[0]**1.5
    eta_delta = long[2] - short[2]
    eta_pred = 2.77*delta_power
    eta_diff = eta_delta - eta_pred
    slope_sd_contribution = .21*delta_power
    eta_sd = math.hypot(short[3], long[3], slope_sd_contribution)
    # Independent expansion calibration; correlation of the two grating fit errors unknown.
    sd_range = [math.hypot(abs(short[3]-long[3]), slope_sd_contribution),
                math.hypot(short[3]+long[3], slope_sd_contribution)]
    kappa_delta = long[4] - short[4]
    modified = [row[2]*(1+shift) for row, shift in zip(ROWS, (.19, .09))]
    # Exact positive cubic example. All frequencies here use a single arbitrary inverse time.
    gamma, alpha, b, C, sample_dt = .3, 1.1, 1.6, 3., .9
    thermal = gamma*(alpha**2+b**2)/C
    a = gamma+2*alpha-thermal
    epsilon = (alpha**2+b**2+2*gamma*alpha-a*thermal)/C-1
    amp = (alpha**2+b**2-C)/((gamma-alpha)**2+b**2)
    sin_amp = (gamma*amp+alpha*(1-amp))/b
    assert min(a, epsilon, thermal, amp, 1-amp) > 0
    times = [sample_dt*i for i in range(7)]
    baseline = [amp*math.exp(-gamma*t)+math.exp(-alpha*t)*(
                (1-amp)*math.cos(b*t)+sin_amp*math.sin(b*t)) for t in times]
    exact, base_bound = seventh_record(baseline, 1e-5)
    assert abs(exact-baseline[6]) < 1e-12
    memory = integrate_memory(C, a, thermal, epsilon, .9, sample_dt)
    memory_prediction, memory_bound = seventh_record(memory, 1e-5)
    assert abs(memory_prediction-memory[6]) > memory_bound
    # Unit longitudinal velocity gradient; omit common equilibrium pressure.
    candidates = ((1., 0.), (.7, .4))
    longitudinal = [-(4*eta/3+zeta) for eta, zeta in candidates]
    transverse = [2*eta/3-zeta for eta, zeta in candidates]
    assert abs(longitudinal[1]-longitudinal[0]) < 1e-14
    assert abs(transverse[1]-transverse[0]+.6) < 1e-14
    q = 2*math.pi/(22.73e-6)
    prefactor = 4*1.054571817e-34*q*q/(3*6.0151228874*1.66053906660e-27)
    return {
        "published_inputs_table_5_1_by_lambda": ROWS,
        "two_rows_long_minus_short": {
            "observed_eta": eta_delta, "predicted_eta_from_expansion": eta_pred,
            "residual": eta_diff, "sd_conditional_independent_grating_fits": eta_sd,
            "signed_residual_over_that_sd": eta_diff/eta_sd,
            "sd_range_unknown_grating_covariance_fixed_theta": sd_range,
            "observed_kappa": kappa_delta, "sd_independent_kappa": math.hypot(short[5],long[5]),
            "kappa_slope_required_if_theta_only": kappa_delta/(long[0]-short[0]),
            "drude_corrected_eta_difference_model_only": modified[1]-modified[0],
        },
        "theta_0462": {"eta_fit": 1.050, "fit_sd": .025,
            "rate_fit_per_s": prefactor*1.050, "fit_rate_sd_fixed_q": prefactor*.025,
            "eta_prediction_expansion": 2.77*.462**1.5+.25,
            "damped_to_longwave_squared_speed": (3862./4034.5)**2},
        "synthetic_seventh_record": {"dt": sample_dt, "C": C, "a": a, "k": thermal,
            "epsilon": epsilon, "memory_tau": .9, "three_mode_samples": baseline,
            "three_mode_seventh_prediction": exact, "finite_memory_samples": memory,
            "per_read_absolute_error_design": 1e-5, "three_mode_error_bound": base_bound,
            "finite_memory_error_bound_for_cubic_test": memory_bound,
            "finite_memory_seventh_prediction": memory_prediction,
            "finite_memory_seventh_residual": memory[6]-memory_prediction},
        "matched_longitudinal_and_distinct_transverse": [longitudinal, transverse],
    }


def rounded(obj):
    if isinstance(obj, (list,tuple)):
        return [rounded(x) for x in obj]
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,float):
        return round(obj, 11)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(rounded(run()), ensure_ascii=False, indent=2)+"\n").encode()
    if args.check:
        if OUTPUT.read_bytes() != data:
            raise SystemExit("independent results differ")
    else:
        OUTPUT.write_bytes(data)
    print("PASS " + hashlib.sha256(data).hexdigest()[:12])
