"""Uncalibrated equal-mode rank test for the complete first-click distribution."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def single_parameters(a, eta, n, gamma):
    # x=2m+1, x'=gamma*(x_b-x)+(2-eta)*a-eta*a*x^2.
    k = eta*a
    gap = math.sqrt(gamma**2+4*k*(gamma*(2*n+1)+(2-eta)*a))
    xplus = 2*(gamma*(2*n+1)+(2-eta)*a)/(gamma+gap)
    xminus = -(gamma+gap)/(2*k)
    r = (2*n+1-xplus)/(2*n+1-xminus)
    return k*xplus, gap, r


def logs_at(times, a, eta, n, gamma, modes, dark=0.0):
    rate, gap, r = single_parameters(a/modes, eta, n, gamma)
    return [dark*t+modes*(rate*t+math.log1p(-r*math.exp(-gap*t))-math.log1p(-r))
            for t in times]


def normalized_det(logs):
    # det of the Hankel matrix divided by product of its diagonal.
    terms = [(2,(1,0,1,-1)), (-1,(0,-1,2,-1)),
             (-1,(0,2,0,-1)), (-1,(2,-1,0,0))]
    values, gradient = [1.0], [0.0]*4
    for prefactor, powers in terms:
        term = prefactor*math.exp(math.fsum(e*l for e,l in zip(powers,logs)))
        values.append(term)
        for index,e in enumerate(powers):
            gradient[index] += term*e
    return math.fsum(values), gradient


def sigma_coefficient(logs, gradient):
    # One independent preparation gives nested Bernoulli indicators for all gates.
    return math.sqrt(math.fsum(x*y*math.expm1(min(li,lj))
                     for li,x in zip(logs,gradient) for lj,y in zip(logs,gradient)))


def single_power_example(a, eta, n, gamma, step_s, dark):
    times = [step_s*j for j in range(1,5)]
    curves = [logs_at(times,a,eta,n,gamma,m,dark) for m in (1,2)]
    determinants = [normalized_det(curve) for curve in curves]
    errors = [sigma_coefficient(curve,g) for curve,(_,g) in zip(curves,determinants)]
    d1,d2 = [d for d,_ in determinants]
    assert abs(d1)<1e-14 and d2>0
    zero_dark = normalized_det(logs_at(times,a,eta,n,gamma,2))[0]
    assert abs(zero_dark-d2)<5e-15
    # Exact squared-Vandermonde independent cross-check for M=2.
    rate,gap,r = single_parameters(a/2,eta,n,gamma)
    alpha,beta = 1/(1-r),-r/(1-r)
    bases = [math.exp((dark+2*rate-i*gap)*step_s) for i in range(3)]
    vandermonde = math.prod((s-t)**2 for s,t in itertools.combinations(bases,2))
    scaled = 2*(alpha*beta)**3*vandermonde*math.exp(-curves[1][1]-curves[1][3])
    assert math.isclose(d2,scaled,rel_tol=1e-7,abs_tol=1e-15)
    timing_sensitivity = []
    for modes,(_,gradient) in zip((1,2),determinants):
        rate,gap,r = single_parameters(a/modes,eta,n,gamma)
        hazards = [dark+modes*(rate+gap*r*math.exp(-gap*t)/(1-r*math.exp(-gap*t)))
                   for t in times]
        timing_sensitivity.append(sum(abs(g)*h for g,h in zip(gradient,hazards)))
    return {"step_us":step_s*1e6, "survival_one":[math.exp(-l) for l in curves[0]],
            "survival_two":[math.exp(-l) for l in curves[1]],
            "D_one_exact":0, "D_two":scaled, "D_standard_error_times_sqrt_N":errors,
            "max_derivative_D_to_independent_time_errors_per_s":timing_sensitivity,
            "per_cut_independent_bias_ns_for_one_third_gap_linearized":
                1e9*scaled/(3*max(timing_sensitivity)),
            "N_one_sample_for_mean_gap_over_3_larger_model_SE":
                math.ceil((3*max(errors)/scaled)**2)}


def onset(power, weights, n, gamma, eta):
    x0 = 2*n+1
    h, hp, hpp = [], [], []
    for w in weights:
        a = power*w
        k = eta*a
        xp = (2-eta)*a-k*x0**2
        xpp = -(gamma+2*k*x0)*xp
        h.append(k*x0)
        hp.append(k*xp)
        hpp.append(k*xpp)
    return math.fsum(h), -math.fsum(hpp)/math.fsum(hp)


def calculate():
    cfg = read(HERE/"inputs.json")
    rb = read(HERE/cfg["thermal"])["values"]
    w_box = read(HERE/cfg["parent_power"])["2012"]["site_count_cases"]["3"][
        "on_axis_point_site_power_interval_W"]
    rates = [cfg["calibrated_photons_low"]*w/(rb["h_Js"]*rb["frequency_Hz"]) for w in w_box]
    a = sum(rates)/2
    n = 1/math.expm1(rb["h_Js"]*rb["frequency_Hz"]/(rb["kB_J_K"]*rb["initial_T_uK"]*1e-6))
    eta, gamma = .16, 2*math.pi*rb["native_linewidth_Hz"]
    ratio = sum(cfg["high_to_low_cavity_photon_ratio"])/2
    blind = 1/(1+2*n*(n+1))
    comparisons = []
    for weights in [(1,),(.5,.5),(.8,.2)]:
        h1,d1 = onset(a,weights,n,gamma,eta)
        h2,d2 = onset(a*ratio,weights,n,gamma,eta)
        measured = (d2-d1)/(2*(h2-h1))
        expected = sum(w**3 for w in weights)/sum(w**2 for w in weights)
        assert abs(measured-expected)<1e-12
        comparisons.append({"weights":weights,"h_low_high_per_s":[h1,h2],
                            "d_low_high_per_s":[d1,d2],"inferred_ratio":measured})
    for power in [a,a*ratio]:
        for m in (1,2,7):
            for t in (.0001,.001,.002):
                calc = logs_at([t],power,blind,n,gamma,m)[0]
                assert abs(calc-blind*power*(2*n+1)*t)<2e-14
    # The high window permits four nested cuts ending by 1 ms. The low window is 2 ms.
    return {"evaluated_point_design":{"a_low_interval_per_s":rates,"a_low_per_s":a,
                "ratio":ratio,"eta_unmeasured_example":eta,"n_initial_and_bath":n,
                "gamma_per_s":gamma,"example_dark_rate_per_s":5.0},
            "analytic_blind_efficiency":blind,
            "blind_eta_interval_for_registered_n":[1/(1+2*nb*(1+nb)) for nb in
                                                      reversed(cfg["thermal_mode_n"])],
            "two_drive_onset":comparisons,
            "one_drive_rank_examples":{
                "low":single_power_example(a,eta,n,gamma,0.0005,5),
                "high":single_power_example(a*ratio,eta,n,gamma,0.00025,5)}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=calculate()
    output=HERE/"independent_results.json"
    if args.write:
        output.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
    else:
        compare(values,read(output))
        print("3723 independent four-bin rank, exact blind locus and two-drive onset passed")
