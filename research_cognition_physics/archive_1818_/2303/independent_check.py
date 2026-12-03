"""Cross-check lagged two-island snapshots by an independent four-state propagator."""
import argparse
from hashlib import sha256
import json
from math import ceil, exp, expm1, log, sin, sqrt
from pathlib import Path

E_CHARGE = 1.602176634e-19
K_B = 1.380649e-23
ENERGY = K_B * 0.350
R_SYS = 580000.0
R_DEMON = 43000.0
HEAT = 19e-18
SYS_SIGN = (-1, 1, 1, -1)
DEMON_SIGN = (1, 1, -1, -1)


def product(left, right):
    return [[sum(left[i][k] * right[k][j] for k in range(4))
             for j in range(4)] for i in range(4)]


def transition(clockwise, counterclockwise, time):
    exits = [r + s for r, s in zip(clockwise, counterclockwise)]
    scale = max(exits)
    identity = [[float(i == j) for j in range(4)] for i in range(4)]
    one = [[0.] * 4 for _ in range(4)]
    for i in range(4):
        one[i][i] = 1.0 - exits[i] / scale
        one[i][(i+1) % 4] = clockwise[i] / scale
        one[i][(i-1) % 4] = counterclockwise[i] / scale
    norm = time * scale
    squarings = 0
    while norm > 1:
        norm *= .5
        squarings += 1
    power = identity
    weight = exp(-norm)
    kernel = [[x * weight for x in row] for row in power]
    for degree in range(1, 26):
        weight *= norm / degree
        power = product(power, one)
        for i in range(4):
            for j in range(4):
                kernel[i][j] += weight * power[i][j]
    for _ in range(squarings):
        kernel = product(kernel, kernel)
    assert max(abs(sum(row)-1) for row in kernel) < 1e-11
    return kernel


def graph(up_s, up_d, down_s, down_d):
    a = up_s + up_d
    b = down_s + down_d
    p = a / (a+b)
    pi = [(1-p)/2, p/2] * 2
    return [up_s, down_d] * 2, [up_d, down_s] * 2, pi


def expectation(pi, kernel, first, second):
    return sum(pi[i]*kernel[i][j]*first[i]*second[j]
               for i in range(4) for j in range(4))


def score(rates, lag, offset=0):
    """Endpoint score with the system readout clock delayed by offset."""
    assert lag >= abs(offset)
    cw, ccw, pi = graph(*rates)
    late = transition(cw, ccw, lag+offset)
    early = transition(cw, ccw, lag-offset)
    return (expectation(pi, late, DEMON_SIGN, SYS_SIGN)
            - expectation(pi, early, SYS_SIGN, DEMON_SIGN))/2


def formula(rates, lag):
    sg, dg, se, de = rates
    a, b = sg+dg, se+de
    h = (a*de - b*dg)/(a+b)
    half = (a+b)/2
    square = ((b-a)/2)**2 - (sg-dg)*(de-se)
    if square > 0:
        nu = sqrt(square)
        propagator = (exp(-(half-nu)*lag) - exp(-(half+nu)*lag)) / (2*nu)
    elif square < 0:
        nu = sqrt(-square)
        propagator = exp(-half*lag)*sin(nu*lag)/nu
    else:
        propagator = exp(-half*lag)*lag
    return 2*h*propagator


def outputs():
    kd = ENERGY/(E_CHARGE**2 * R_DEMON)
    ks = 2*ENERGY/(E_CHARGE**2 * R_SYS)
    total = kd+ks
    h = HEAT/ENERGY
    p = .005  # prospective additional joint occupancy result, never fitted
    relaxation = total/(1-2*p)
    dg = (p*kd-h)/(1-2*p)
    sg = p*relaxation-dg
    rates = (sg, dg, sg+ks, dg+kd)
    assert min(rates) >= 0
    assert abs((p*rates[3]-(1-p)*rates[1])/h - 1) < 1e-13
    times = [2e-9, 4e-9, 6e-9]
    scores = [score(rates,t) for t in times]
    for t, observed in zip(times,scores):
        assert abs(observed - formula(rates,t)) < 2e-13
    rho = exp(-relaxation*times[0])
    cw, ccw, pi = graph(*rates)
    excited = (0,1,0,1)
    rho_from_bits = (expectation(pi, transition(cw,ccw,times[0]), excited, excited)
                     -p*p)/(p*(1-p))
    assert abs(rho-rho_from_bits) < 5e-13
    holdout = scores[1]**2/scores[0] - rho*scores[0]
    assert abs(scores[2]-holdout) < 8e-13
    # V=0 and a common electron temperature. No stationary current.
    ns = 1e-9
    thermal = 1/expm1(.350/.077)
    equilibrium = (ks*thermal,kd*thermal,ks*(1+thermal),kd*(1+thermal))
    delayed = [score(equilibrium,2*ns,s*ns) for s in (1,-1,0)]
    assert abs(delayed[0]+delayed[1]) < 5e-13 and abs(delayed[2]) < 5e-13
    ceiling = 2*h/total
    assert abs(delayed[0]) > ceiling
    for rs in [(2,1,1,2),(7,1,1,7),(1,0,0,1),(1.1,2.5,3.5,4.1)]:
        for t in [.25,.8,4.7]:
            assert abs(score(rs,t)-formula(rs,t)) < 1e-13
    return {
        "printed_central_SI": {"J_in_kelvin": .350, "R_system_single_ohm": R_SYS,
                               "R_demon_parallel_ohm": R_DEMON, "demon_heat_watt": HEAT,
                               "bias_V": 20e-6},
        "sequential_model": {"net_demon_events_per_second": h,
                             "demon_rate_asymmetry_per_second": kd,
                             "system_rate_asymmetry_per_second": ks,
                             "S_slope_at_zero_per_second": 2*h,
                             "parity_decay_time_upper_ns": 1e9/total,
                             "abs_endpoint_score_ceiling": ceiling,
                             "minimum_excited_population": h/kd},
        "prospective_if_p_eq_0p005": {"p": p, "rates_sg_dg_se_de_per_second": rates,
                                      "lags_ns": [2,4,6], "scores": scores,
                                      "parity_correlation_at_2ns": rho,
                                      "6ns_score_predicted_from_first_two": holdout},
        "zero_bias_control_77mK": {"lag_ns": 2, "relative_offset_ns": [1,-1,0],
                                   "directed_scores": [round(x,13) for x in delayed],
                                   "delay_swap_mean": round((delayed[0]+delayed[1])/2,13)},
        "sampling": {"independent_pairs_for_Hoeffding_95_halfwidth_0p001":
                     ceil(2*log(40)/.001**2)}
    }


def rounded(obj):
    if isinstance(obj, float):
        return float(format(obj, ".10g")) if obj else 0.0
    if isinstance(obj, (tuple, list)):
        return [rounded(x) for x in obj]
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(rounded(outputs()), indent=2, sort_keys=True)+"\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("different from independent_results.json")
    else:
        target.write_bytes(data)
    print("2303 independent", sha256(data).hexdigest()[:12])
