"""Cross-predict a third Raman ratio and the response of a neutral collision probe."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent
C2 = (6.62607015e-34 * 299792458 * 100) / 1.380649e-23  # cm K, SI definitions


def json_at(path):
    return json.loads(path.read_bytes())


def raman(cfg):
    nu = np.array(cfg["wavenumber_cm_inverse"])
    temps = np.array(cfg["effective_T_K_at_10K"])
    b = np.array(cfg["pump_b_from_full_scan"])
    y = -C2 * nu / temps
    q = np.exp(y)
    # Fit only the two outer bands. The ratio gain is common and unknown.
    t = (nu[1] - nu[0]) / (nu[2] - nu[0])
    predicted = (1-t)*y[0] + t*y[2]
    discrepancy = predicted-y[1]
    linear = y[0] + (nu-nu[0])*(y[2]-y[0])/(nu[2]-nu[0])
    assert discrepancy > 0 and y[2] < y[0]
    np.testing.assert_allclose(abs(linear - discrepancy/2 - y), discrepancy/2)
    cold, hot = cfg["illustrative_two_temperature_sources_K"]
    qc, qh = np.exp(-C2*nu/cold), np.exp(-C2*nu/hot)
    hot_fraction = (q-qc)/(qh-qc)
    assert all((hot_fraction>0) & (hot_fraction<1))
    np.testing.assert_allclose((1-hot_fraction)*qc+hot_fraction*qh,q,atol=1e-18)
    # Half-degree intervals test only the printed precision, not measurement errors.
    min_inversion = math.exp(-C2*nu[2]/(temps[2]-.5) + C2*nu[1]/(temps[1]+.5))
    s1,e1 = cfg["cross_section_610_units_1e_minus15_cm2_temperature_scan"]
    s2,e2 = cfg["cross_section_610_units_1e_minus15_cm2_power_scan"]
    assert min_inversion>1 and abs(s2-s1)<e1+e2
    return dict(corrected_ratios_reconstructed_from_reported_T=q.tolist(),
                withheld_1360_from_610_and_1650=math.exp(predicted),
                ratio_prediction_over_reconstruction=math.exp(discrepancy),
                endpoint_fit_T_K=-C2*(nu[2]-nu[0])/(y[2]-y[0]),
                sharp_uniform_multiplicative_error_needed=math.exp(discrepancy/2),
                high_over_middle=q[2]/q[1],high_over_middle_allowing_print_rounding=min_inversion,
                high_over_middle_in_pump_b_column_of_same_table=b[2]/b[1],
                unequal_hot_fractions_counterexample=hot_fraction.tolist(),
                power_scan_slope_residual_in_reported_errors=(cfg["anti_stokes_power_law_slope_and_error"][0]-2)/cfg["anti_stokes_power_law_slope_and_error"][1],
                power_over_temperature_scan_cross_section=s2/s1,
                cross_section_difference_1e_minus15_cm2=s2-s1,
                overlap_of_one_reported_width_intervals_1e_minus15_cm2=[max(s1-e1,s2-e2),min(s1+e1,s2+e2)])


def thermometer(cfg):
    source = json_at(HERE / cfg["source_parameters"])
    witnesses = json_at(HERE / cfg["source_witnesses"])
    parameters = json_at(HERE / cfg["detector_parameters"])
    scattering = run_path(str(HERE / cfg["detector_hamiltonian"]))["scattering"]
    beta = source["beta_times_J"]
    assert (source["kinetic_band"],beta)==([0,4],.7)
    assert witnesses["full_address_kernel_difference_below"]<1e-12
    bands = np.array(cfg["passbands_J"])
    edges = witnesses["centers_and_units"]["edges"]
    assert bands[0,1]<edges[0]
    for i in [1,2]:
        assert edges[i-1]<bands[i,0]<bands[i,1]<edges[i]
    np.testing.assert_allclose(bands[:,1]-bands[:,0],.1)
    cases = {"thermal":[1.,1.,1.]}
    for row in witnesses["candidates"]:
        cases[row["flux"]] = [1.,*row["amplitudes"][:2]]
    pairs = cfg["training_pairs"]+[cfg["held_pair"]]
    z = -math.expm1(-4*beta)/beta
    all_cases = {}
    for name,u in cases.items():
        out = []
        for i,j in pairs:
            lo,hi = bands[i]
            gap = bands[j,0]-lo
            setup = dict(parameters,stop_gap=gap)
            def integrate(order):
                nodes,weights = np.polynomial.legendre.leggauss(order)
                result = np.zeros(2)
                for node,weight in zip(nodes,weights):
                    x = (lo+hi + node*(hi-lo))/2
                    r,t = scattering(x+gap, setup)
                    up = abs(r[1,0])**2 + abs(t[1,0])**2
                    down = abs(r[0,1])**2 + abs(t[0,1])**2
                    assert 0<up<=1 and abs(up-down)<1e-14
                    result += (weight*(hi-lo)/(2*z))*np.array([
                        math.exp(-beta*(x+gap))*u[j]*up,
                        math.exp(-beta*x)*u[i]*down])
                return result
            rates = integrate(16)
            np.testing.assert_allclose(rates,integrate(32),rtol=2e-14,atol=1e-16)
            ratio = rates[0]/rates[1]
            np.testing.assert_allclose(ratio,math.exp(-beta*gap)*u[j]/u[i])
            out.append(dict(gap_J=gap,up_per_arrival=rates[0],down_per_arrival=rates[1],ratio=ratio))
        blind = out[0]["ratio"]*out[1]["ratio"]
        np.testing.assert_allclose(blind,out[2]["ratio"])
        all_cases[name]=dict(windows=out,third_from_first_two=blind)
    assert math.isclose(all_cases["minus"]["third_from_first_two"]/all_cases["plus"]["third_from_first_two"],9.)
    p0,p1=(all_cases[s]["windows"][2]["up_per_arrival"] for s in ("plus","minus"))
    threshold=math.log((1-p0)/(1-p1))/math.log(p1*(1-p0)/(p0*(1-p1)))
    def bernoulli_kl(p):
        return threshold*math.log(threshold/p)+(1-threshold)*math.log((1-threshold)/(1-p))
    assert p0<threshold<p1 and abs(bernoulli_kl(p0)-bernoulli_kl(p1))<1e-14
    all_cases["ready_arrival_test"] = dict(
        excited_event_frequency_threshold=threshold,
        enough_independent_ground_prepared_arrivals_for_each_error_below_one_percent=
        math.ceil(math.log(100)/min(bernoulli_kl(p0),bernoulli_kl(p1))))
    return all_cases


def rounded(x):
    if isinstance(x,dict): return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list): return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)): return float(format(x,".11g"))
    return x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json_at(HERE/"inputs.json")
    result=rounded(dict(raman=raman(cfg["experiment"]),neutral_probe=thermometer(cfg["model"])))
    raw=(json.dumps(result,sort_keys=True,indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if parser.parse_args().check:
        assert json_at(dest)==result,"Stored results differ"
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
