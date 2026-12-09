"""One production ratio, two mass gradients, two decay ratios."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fg(a):
    """Triangle functions for argument a=4m²/Q², above and below pair threshold."""
    if a >= 1:
        angle = math.asin(1/math.sqrt(a))
        return angle**2, math.sqrt(a-1)*angle
    beta = math.sqrt(1-a)
    log_cut = 2*math.atanh(beta) - 1j*math.pi
    return -log_cut**2/4, beta*log_cut/2


def loop_terms(mass, mh):
    sw2 = 1 - (mass['W']/mass['Z'])**2
    cw = math.sqrt(1-sw2)
    tan2 = sw2/cw**2
    diphoton, zgamma, gluon = {}, {}, {}
    quantum = {'t':(3,2/3,0.5),'b':(3,-1/3,-0.5),
               'c':(3,2/3,0.5),'tau':(1,-1,-0.5)}
    for label in ('W',*quantum):
        a = (2*mass[label]/mh)**2
        b = (2*mass[label]/mass['Z'])**2
        f,g = fg(a)
        fz,gz = fg(b)
        d = a-b
        i1 = a*b/(2*d) + (a*b)**2*(f-fz)/(2*d*d) + a*a*b*(g-gz)/(d*d)
        i2 = -a*b*(f-fz)/(2*d)
        if label == 'W':
            diphoton[label] = -(2+3*a+3*a*(2-a)*f)
            zgamma[label] = cw*(4*(3-tan2)*i2+((1+2/a)*tan2-(5+2/a))*i1)
        else:
            nc,q,iso = quantum[label]
            fermion = 2*a*(1+(1-a)*f)
            diphoton[label] = nc*q*q*fermion
            zgamma[label] = 2*nc*q*(iso-2*q*sw2)/cw*(i1-i2)
            if nc==3:
                gluon[label] = fermion
    return {'g':gluon,'gamma':diphoton,'Zgamma':zgamma}


def relative_width(terms, k):
    return abs(sum(terms.values())+(k-1)*terms['t'])**2 / abs(sum(terms.values()))**2


def normalized_quadratic(coeff, k):
    a,b,c = coeff
    return (a*k*k+b*k+c)/(a+b+c)


def roots(coeff, measured, fraction):
    # VBF scaling is 1; remove the nominal SM bbH/ggF at k_b=1.
    goal = (1+fraction)/measured-fraction
    a,b,c = coeff
    disc = b*b-4*a*(c-goal*(a+b+c))
    return [(-b+sign*math.sqrt(disc))/(2*a) for sign in (1,-1)]


def calculate(data):
    atlas = data['ATLAS']
    cms = data['CMS']
    m = data['mass_GeV']
    atlas_loops = loop_terms(m,m['H_ATLAS'])
    cms_loops = loop_terms(m,m['H_CMS'])
    rc,minus,plus = atlas['ratio_VBF_over_ggF_norm']
    bbh = atlas['bbH_over_ggF_SM']
    coeff = atlas['ggF_coeff_tt_tb_bb']
    rsm = cms['SM_theory_Zgamma_over_gammagamma'][0]
    def predictions(k):
        prod = (normalized_quadratic(coeff,k)+bbh)/(1+bbh)
        gamma = relative_width(atlas_loops['gamma'],k)
        zg = relative_width(cms_loops['Zgamma'],k)
        return dict(kappa_t=k,grouped_ggF_over_VBF=prod,
                    gamma_over_ZZ_norm=gamma,
                    gamma_over_ZZ_ATLAS_polynomial=normalized_quadratic(atlas['gammagamma_coeff_tt_tW_WW'],k),
                    Zgamma_over_gamma=rsm*zg/relative_width(cms_loops['gamma'],k),
                    Zgamma_over_gamma_ATLAS_polynomials=rsm*normalized_quadratic(
                        atlas['Zgamma_coeff_tt_tW_WW'],k)/normalized_quadratic(atlas['gammagamma_coeff_tt_tW_WW'],k))
    central = roots(coeff,rc,bbh)
    scans = [roots(coeff,v,bbh) for v in (rc-minus,rc+plus)]
    bands = {}
    for i,name in enumerate(('positive','negative')):
        rows = [predictions(row[i]) for row in scans]
        bands[name]={key: sorted(row[key] for row in rows) for key in ('kappa_t','gamma_over_ZZ_norm','Zgamma_over_gamma')}
    # Independently compute gluon-Born reflection axis incl. the absorptive part.
    glu = atlas_loops['g']
    t=glu['t']
    light=sum(glu[k] for k in ('b','c'))
    born_coeff = [abs(t)**2,2*(t*light.conjugate()).real,abs(light)**2]
    pos,neg=central
    delta = (pos-neg)*atlas_loops['gamma']['t']
    a_pos = sum(atlas_loops['gamma'].values())+(pos-1)*atlas_loops['gamma']['t']
    a_neg = sum(atlas_loops['gamma'].values())+(neg-1)*atlas_loops['gamma']['t']
    assert abs(a_neg+delta-a_pos)<1e-12 and abs(delta.imag)<1e-12
    t_gamma=atlas_loops['gamma']['t']
    fixed_gamma=sum(atlas_loops['gamma'].values())-t_gamma
    center_g=-coeff[1]/(2*coeff[0])
    center_gamma=-(fixed_gamma*t_gamma.conjugate()).real/abs(t_gamma)**2
    gamma_curve=abs(t_gamma)**2/abs(fixed_gamma+t_gamma)**2
    analytic_difference=2*gamma_curve*(pos-neg)*(center_g-center_gamma)
    check_difference=relative_width(atlas_loops['gamma'],pos)-relative_width(atlas_loops['gamma'],neg)
    assert abs(analytic_difference-check_difference)<1e-12
    for k in central:
        assert abs(predictions(k)['grouped_ggF_over_VBF']-1/rc)<1e-12
    def pack(terms):
        return {label:[complex(val).real,complex(val).imag] for label,val in terms.items()}
    return {'inputs_to_one_loop_at_ATLAS_mass':{k:pack(v) for k,v in atlas_loops.items()},
            'central':{name:predictions(k) for name,k in zip(('positive','negative'),central)},
            'endpoints_of_calibration_band':bands,'born_production_roots_for_comparison':roots(born_coeff,rc,bbh),
            'ignoring_small_bbH_group_roots':roots(coeff,rc,0),
            'production_diphoton_quadratic_centers':[center_g,center_gamma],
            'diphoton_positive_minus_negative_from_centers':analytic_difference,
            'finite_mass_over_heavy_amplitudes':{'top':t/(4/3),'W':atlas_loops['gamma']['W']/(-7)},
            'real_extra_gamma_amplitude_mapping_negative_to_positive':delta.real,
            'ATLAS_data_gamma_over_ZZ_band':[atlas['ratio_gammagamma_over_ZZstar_norm'][0]+s*atlas['ratio_gammagamma_over_ZZstar_norm'][i] for s,i in ((-1,1),(1,2))],
            'CMS_data_Zgamma_over_gamma_band':[cms['Zgamma_over_gammagamma'][0]+s*cms['Zgamma_over_gammagamma'][i] for s,i in ((-1,1),(1,2))]}


def rounded(item):
    if isinstance(item,dict):
        return {k:rounded(v) for k,v in item.items()}
    if isinstance(item,list):
        return [rounded(v) for v in item]
    return round(item,8)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    options=parser.parse_args()
    inputs=json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    output=rounded(calculate(inputs))
    target=HERE/'results.json'
    if options.check:
        assert output==json.loads(target.read_text(encoding='utf-8'))
        print('3182 OK: grouped production reflection, W/fermion loops, two independent decay ratios')
    else:
        target.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
