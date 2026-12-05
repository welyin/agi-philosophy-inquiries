"""Reproduce the printed normalization and the conditional four-bin phase witness."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def joint_marks(common_fraction, even):
    # Mixture with an unmarked path; signs change only the received mode phases.
    vectors = list(itertools.product((-1, 1), repeat=4))
    if even:
        vectors = [v for v in vectors if math.prod(v) == 1]
    events = [(v, (1-common_fraction)/len(vectors)) for v in vectors]
    events.append(((1, 1, 1, 1), common_fraction))
    def moment(indices):
        return sum(weight*math.prod(v[i] for i in indices) for v, weight in events)
    return ([moment(subset) for size in (1, 2, 3)
             for subset in itertools.combinations(range(4), size)], moment(range(4)))


def calc(d):
    p, design = d["published_text"], d["designed"]
    k1, k2 = p["energy_leak_per_s_millions"]
    flux = p["flux_each_arm_millions_per_s"]
    n = p["geometric_populations_same_sentence"]
    k = math.sqrt(k1*k2)
    scales = [f/pop for f, pop in zip(flux, n)]
    best = 2/(1/scales[0]+1/scales[1])
    fpad = design["rounding_test_flux_millions_per_s"]
    npad = design["rounding_test_population"]
    kranges = [[(f-fpad)/(pop+npad), (f+fpad)/(pop-npad)] for f, pop in zip(flux, n)]
    assert kranges[0][0] > kranges[1][1]
    tau = design["spacing_ns"]*1e-9
    sigma = p["single_photon_line_sigma_MHz"]*1e6
    u = 2*math.pi*tau*sigma
    x = 2*math.pi*tau*p["parasitic_frequency_approx_kHz"]*1e3
    g = [math.exp(-0.5*(u*i)**2) for i in (1, 2, 3)]
    leakage = design["high_frequency_variance_fraction_test"]
    def floor(r):
        return max(-1, 1-2*u*u*(r + (1-r)*min(1., x*x)))
    echo_ideal = g[0]*g[1]*g[1]/g[2]
    brownian = [g[0]**i for i in (1, 2, 3)]
    echo_fast = brownian[0]*brownian[1]**2/brownian[2]
    assert abs(echo_ideal-1) < 1e-12 and abs(echo_fast-g[0]**2)<1e-12
    for response, echo in ((g, echo_ideal), (brownian, echo_fast)):
        for m in (0.41, 0.93):
            f1, f2, f3 = [m*m*z for z in response]
            observed_eighth = m**4*echo
            assert abs(observed_eighth*f3-f1*f2*f2) < 1e-12
    mono = math.exp(-0.5*u**2*(4*math.sin(x/2)*math.sin(x)/x)**2)
    assert floor(0) <= mono <= 1
    m0, c0 = joint_marks(design["common_unmarked_fraction"], False)
    m1, c1 = joint_marks(design["common_unmarked_fraction"], True)
    assert max(abs(a-b) for a,b in zip(m0,m1)) < 1e-12
    ideal_n = []
    for beta, detuning in zip(p["drives_fig4"], p["detuning_MHz"]):
        detuning_ratio = 2*math.pi*detuning/((k1+k2)/2)
        ideal_n.append(k/(k1+k2)*beta**2/(1 + detuning_ratio**2-beta**2))
    return {
        "leak_reconstructed_from_frequency_Q_M_per_s":[2*math.pi*f*1000/q for f,q in zip(p["frequencies_GHz"],p["Q"])],
        "geometric_leak_M_per_s":k, "population_implied_by_flux":[f/k for f in flux],
        "flux_implied_by_labels_M_per_s":[pop*k for pop in n],
        "two_flux_to_population_double_ratio":scales[1]/scales[0],
        "common_scale_minimax_rel_to_printed_flux":{"scale":best,
            "error":max(abs(best/s-1) for s in scales)},
        "conditional_rounding_scale_intervals":kranges,
        "linear_vacuum_model_n_by_drive_not_an_independent_measurement":ideal_n,
        "quasistatic_envelope_at_1_2_3_delays":g,
        "four_bin_quasistatic":echo_ideal, "four_bin_independent_increments_same_first_lag":echo_fast,
        "measurable_eighth_to_first_lag_squared_quasistatic_then_independent":[echo_ideal/g[0]**2, echo_fast/g[0]**2],
        "single_line_Gaussian_70kHz_echo":mono,
        "nonGaussian_spectral_floor_zero_leak":floor(0),
        "nonGaussian_spectral_floor_one_percent_leak":floor(leakage),
        "largest_leakage_for_echo_floor_0p9":((1-.9)/(2*u*u)-x*x)/(1-x*x),
        "matching_masks":{"number_of_matching_ordinary_moments":len(m0),
            "moments_order_1_to_3":m0, "four_mask_products":[c0,c1]}}


def rounded(x):
    if isinstance(x,float):
        return round(x,12)
    if isinstance(x,list):
        return [rounded(i) for i in x]
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    payload = (json.dumps(rounded(calc(inputs)), indent=2, ensure_ascii=False)+"\n").encode()
    dest = HERE/"results.json"
    if args.check:
        if dest.read_bytes() != payload:
            raise SystemExit("results.json differs")
    else:
        dest.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
