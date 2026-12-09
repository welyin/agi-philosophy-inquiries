"""GALLEX isotope, electric calorimetry and Ge-yield cross-checks; no raw-event fit."""
import argparse
import json
import math
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
WATT_PER_PBQ_KEV = 0.1602176634  # 1e15 * 1e3 * exact elementary charge


def daughter_ratio(first, cumulative, first_sd, cumulative_sd, factor_ratio):
    # Independent assays x, t. The two source increments x, t-x covary.
    increment = cumulative - first
    ratio = factor_ratio * increment/first
    d_first = -factor_ratio*cumulative/first**2
    d_total = factor_ratio/first
    sigma = math.hypot(d_first*first_sd, d_total*cumulative_sd)
    rho = -first_sd/math.hypot(first_sd,cumulative_sd)
    return dict(increment_ppm=increment,increment_stat_sd_ppm=math.hypot(first_sd,cumulative_sd),
                statistical_correlation=rho,A2_over_A1=ratio,counting_sd=sigma)


def calc():
    b = daughter_ratio(711.7,1464.8,11.8,23.7,
                       (67.1/753.1)/(65.2/711.7))
    r, dr = b['A2_over_A1'],b['counting_sd']
    assert math.isclose(r,67.1/65.2,rel_tol=1.e-14)
    coeff = 0.1866/0.1856
    z1,z2,dz1,dz2=11.2,10.5,1.1,1.2
    predicted=z1*coeff*r
    sd=math.hypot(dz1*coeff*r,z1*coeff*dr)
    ratio=(z2/z1)/(coeff*r)
    ratio_sd=ratio*math.sqrt((dz1/z1)**2 +(dz2/z2)**2 +(dr/r)**2)
    daughter=65.2
    first_q=385/(WATT_PER_PBQ_KEV*daughter)
    q_sd=first_q*math.hypot(13/385,1.2/daughter)
    checks = {}
    for name, calor, heatunc, A, Aunc in (
            ('1994_final',61.9,3.0,65.2,1.2),('1995_final',65.2,6.,67.1,2.5)):
        ratio_heat=calor/A
        checks[name]={'heat_activity_over_V':ratio_heat,
            'unc_assume_independent_devices':ratio_heat*math.hypot(heatunc/calor,Aunc/A)}
    return {'BNL_repeated_material':b,'Ga_detector_geometry_ratio':coeff,
            'Ge_counts_per_day_EOB_2010_pulse_shape':[z1,z2],
            'Ge_statistical_uncertainty':[dz1,dz2],
            'Ge2_pred_per_day':predicted,'Ge2_pred_sd_propagated':sd,
            'Ge2_obs_minus_pred_per_day':z2-predicted,
            'Ge2_difference_sd':math.hypot(sd,dz2),
            'double_ratio_detector2_over_detector1':ratio,
            'double_ratio_sd':ratio_sd,
            'published_event_selection_version_sensitivity':{
                '2010_Ge_pulse_shape_equiv_PBq':[60.4,56.1],
                '1998_Ge_equiv_PBq':[64.,57.9],
                '1998_Ge_BNL_normalized_relative':(57.9/64.)/r,
                '2010_Ge_BNL_normalized_relative':(56.1/60.4)/r,
                'Karlsruhe_V_activity_ratio_rounded':72.3/66.0},
            '1995_preliminary_publication_on_first_exposure':{
                'electric_heat_W':[385,13],'input_heat_per_decay_keV':[36.51,0.16],
                'PBq_from_rounded_watts_and_input_q':385/(WATT_PER_PBQ_KEV*36.51),
                'heat_per_decay_keV_using_final_BNL_assay':first_q,
                'unc_from_watts_and_BNL':q_sd},
            '1998_final_calorimetric_activity_compared_to_daughter':checks,
            'restrictions':['1994 preliminary W and later revised PBq are same exposure',
                 'no 1995 raw-watt reading inferred',
                 'same target, small geometry change included',
                 'two Ge rates have statistical errors, run-dependent systematics not fully given',
                 'BNL 1% common concentration scale cancels in ratio',
                 'no short-baseline survival or absolute capture strength isolated']}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    results=calc()
    target=FOLDER/'independent_results.json'
    if args.check:
        if json.loads(target.read_text(encoding='utf-8'))!=results:
            raise SystemExit('independent results mismatch')
        print('3727 independent check OK')
    else:
        target.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
