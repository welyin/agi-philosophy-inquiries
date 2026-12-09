"""Ideal 51Cr electron recoil spectra, after profiling an unknown absolute fluence."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

FOLDER = Path(__file__).resolve().parent
LINES = [(0.7524,0.0140),(0.7518,0.0842),(0.7465,0.8025),
         (0.4323,0.0015),(0.4317,0.0092),(0.4264,0.0886)]
MASS = 0.51099895
S2 = 0.23867  # illustrative fixed tree-level input
THRESHOLD = 0.25


def endpoint(E):
    return 2.*E**2/(MASS+2.*E)


def polynomial(E, electron):
    left = S2 + (0.5 if electron else -0.5)
    return np.array([left**2 + S2**2,
                     -2*S2**2/E - left*S2*MASS/E**2,
                     S2**2/E**2])


def primitive(p,t):
    return p[0]*t + (p[1]/2.)*t**2 + (p[2]/3.)*t**3


def row(low, high):
    values = np.zeros((2,2))
    for E,w in LINES:
        upper = min(high,endpoint(E))
        if upper <= low:
            continue
        for i,electron in enumerate([True,False]):
            polynomial_coeffs = polynomial(E,electron)
            values[int(E<0.6),i] += w*(primitive(polynomial_coeffs,upper)
                                          -primitive(polynomial_coeffs,low))
    return values


def pair_profile(windows):
    group_rows = np.array([row(lo,hi) for lo,hi in windows])
    response = group_rows.sum(axis=1)
    ratios = response[:,1]/response[:,0]
    norms = np.linalg.norm(response,axis=0)
    return {'windows_MeV':windows,'flavor_response_mev':response.tolist(),
            'flavor_ratio_non_e_over_e':ratios.tolist(),
            'condition_number_columns_unit_norm':float(np.linalg.cond(response/norms)),
            'elementary_response_rows_eH_xH_eL_xL':group_rows.reshape(len(windows),4).tolist(),
            'rank_common_two_flavor_fluxes':int(np.linalg.matrix_rank(response)),
            'rank_independent_four_flavor_fluxes':int(np.linalg.matrix_rank(group_rows.reshape(len(windows),4)))}


def full_spectrum(n):
    edges=[THRESHOLD]+sorted(endpoint(E) for E,_ in LINES)
    nodes, weights = leggauss(n)
    tracks=[]
    candidates=[]
    for a,b in zip(edges[:-1],edges[1:]):
        mid,delta=(a+b)/2.,(b-a)/2.
        species = [sum(w*polynomial(E,f) for E,w in LINES if endpoint(E)>mid)
                   for f in [True,False]]
        e,x=species
        # Extrema of x/e per smooth segment; include BOTH limits at every line endpoint.
        coefficients=[x[2]*e[1]-x[1]*e[2],
                      2*(x[2]*e[0]-x[0]*e[2]),x[1]*e[0]-x[0]*e[1]]
        roots=np.roots(coefficients)
        points=[a,b]+[root.real for root in roots if abs(root.imag)<1e-12 and a<root.real<b]
        evaluate=lambda p,t: (p[2]*t+p[1])*t+p[0]
        for p in points:
            candidates.append(float(evaluate(x,p)/evaluate(e,p)))
        t=mid+delta*nodes
        tracks.extend(zip(delta*weights,evaluate(e,t),evaluate(x,t)))
    quadrature,e,x=np.array(tracks).T
    f0=quadrature*e
    ref=f0.sum()
    f0/=ref
    ratio=x/e
    avg=float(f0@ratio)
    score_variance=float(f0@(ratio-avg)**2)
    other=0.8+0.2*ratio
    reduced=float(f0@other)
    # Fixed expected sample size: compare only shapes conditional on the total number.
    relative_log=-np.log(other/reduced)
    divergence=float(f0@relative_log)
    count=1400
    return {'threshold_MeV':THRESHOLD,'exact_piecewise_extrema_ratio':[min(candidates),max(candidates)],
            'r_mean':avg,'profiled_info_per_event_p_near_1':score_variance,
            'rigorous_upper_info_range_squared_over_4':(max(candidates)-min(candidates))**2/4.,
            'proposal_1996_hypothetical_signal_count':count,
            'ideal_local_inverse_sqrt_information':1/math.sqrt(count*score_variance),
            'known_fluence_total_rate_only_local_sigma':1/(math.sqrt(count)*(1-avg)),
            'total_rate_ratio_for_active_P0p8':reduced,
            'same_known_flux_equal_rate_cases_e_other_sterile':[
                [0.8,0.2,0.0],[reduced,0.0,1.-reduced]],
            'ga_cross_section_case_B_over_A_equal_counts':0.8/reduced,
            'shape_only_KL_per_event_P1_to_0p8':divergence,
            'necessary_count_for_both_errors_le_0p05':math.ceil(0.9*math.log(19)/divergence),
            'pinsker_upper_total_variation_1400_events':math.sqrt(count*divergence/2),
            'equal_prior_optimal_error_lower_bound_1400':(1-math.sqrt(count*divergence/2))/2}


def calc():
    assert math.isclose(sum(w for _,w in LINES),1.,abs_tol=1e-12)
    spectrum=full_spectrum(48)
    crosscheck=full_spectrum(32)
    for name,value in spectrum.items():
        if isinstance(value,float):
            assert math.isclose(value,crosscheck[name],rel_tol=5e-8,abs_tol=1e-13)
    assert spectrum['profiled_info_per_event_p_near_1']<=spectrum['rigorous_upper_info_range_squared_over_4']
    result = {'line_energy_MeV_and_probability':LINES,'endpoint_MeV':[endpoint(E) for E,_ in LINES],
              'tree_weak_angle_sin_squared':S2,'two_windows':pair_profile([[.20,.26],[.34,.54]]),
              'two_windows_250keV_threshold':pair_profile([[.25,.265],[.34,.54]]),
              'whole_spectrum':spectrum,'new_electron_events_measured':False}
    # Independent numpy builds may round integration and SVD differently.
    return json.loads(json.dumps(result,default=float))


def rounded(item):
    if isinstance(item,dict):
        return {name:rounded(value) for name,value in item.items()}
    if isinstance(item,list):
        return [rounded(value) for value in item]
    if isinstance(item,float):
        return float(format(item,'.9g'))
    return item


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=rounded(calc())
    target=FOLDER/'independent_results.json'
    if args.check:
        if json.loads(target.read_text(encoding='utf-8'))!=result:
            raise SystemExit('independent results mismatch')
        print('3728 independent check OK')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
