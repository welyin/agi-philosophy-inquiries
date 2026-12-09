"""Which 51Cr gallium channels are actually identified by a 175-keV delayed tag?"""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def results():
    # Fixed from round 3728. Normalization relative to the ground-state cross section.
    p_a,p_b=0.8,0.84231242
    k=p_a/p_b
    b=0.004777  # nuclear cascade model, Table I of Wang et al.
    half_ns=81.0
    lifetime=half_ns/math.log(2.)
    photon=1./(1.+0.0915)
    time_window=(50.,350.)
    gate=math.exp(-time_window[0]/lifetime)-math.exp(-time_window[1]/lifetime)
    threshold=(1.-k)/(k*(1.-b))
    x_a,y_a=0.02,0.06
    y_b=k*y_a-(1.-k)/(1.-b)
    x_b=k*x_a+b*(1.-k)/(1.-b)

    def read(p,x,y):
        return {'all':p*(1+x+y),'corrected_175_delayed':p*(x+b*y),
                '500_direct_or_nonfeeding_ideal':p*(1-b)*y}

    a,bcase=read(p_a,x_a,y_a),read(p_b,x_b,y_b)
    for name in ['all','corrected_175_delayed']:
        assert math.isclose(a[name],bcase[name],abs_tol=2.e-15)
    assert x_b>0. and y_b>0.
    # This restricted interval treats the 68%-CL model estimate as a range for sensitivity,
    # without assigning a probability or a confidence level to this conditional inference.
    ylo,yhi=[0.220*q for q in [0.198-0.024,0.198+0.024]]
    restricted_min=(1+(1-b)*ylo)/(1+(1-b)*yhi)
    assert restricted_min>k
    # keV. The 407.63 sum-energy offset is the convention of Wang et al. (2020).
    source_energies=[426.4,431.7,432.3,746.5,751.8,752.4]
    ca2026=11.476
    oldest=11.468
    return {'p_e_A_B':[p_a,p_b],'sigma_B_over_A_for_equal_Ga':k,
            'conditional_B500_feed_175':b,'total_175_conversion_coefficient':0.0915,
            '175_photon_emission_fraction':photon,'half_life_175_ns':half_ns,
            'tau_175_ns':lifetime,'test_time_window_ns':list(time_window),
            'time_only_efficiency':gate,'gamma_only_ideal_time_efficiency':photon*gate,
            'hypothetical_500_feed_175_photon_and_gate':b*photon*gate,
            'hypothetical_kinetic_prompt_plus_contained_prompt_gammas_keV':
                        [n-407.63 for n in source_energies],
            'literature_tag_cross_section_all_four_lines_in_1e_minus46_cm2':[1.39,1.34],
            'positivity_requires_yA_ge':threshold,
            'free_case_sigma175_500_over_sigma0_A':[x_a,y_a],
            'free_case_sigma175_500_over_sigma0_B':[x_b,y_b],
            'free_case_yields_A':a,'free_case_yields_B':bcase,
            'conditional_y500_range': [ylo,yhi],
            'equal_tag_and_total_imply_k_ge_in_y500_range':restricted_min,
            'conditional_half_life_days_if_only_lifetime_scales_sigma':ca2026/k,
            'measured_half_lives_days_2024_2026':[oldest,ca2026],
            'coupling_or_matrix_element_fixed_by_lifetime_alone':False,
            'gallex_175_tag_observed':False}


def rounded(value):
    if isinstance(value,dict):
        return {key:rounded(v) for key,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return float(format(value,'.10g')) if isinstance(value,float) else value


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=rounded(results())
    target=HERE/'independent_results.json'
    if args.check:
        if json.loads(target.read_text(encoding='utf-8'))!=data:
            raise SystemExit('independent results mismatch')
        print('3730 independent check OK')
    else:
        target.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
