"""Real BeEST peak arithmetic and a branch-tagged two-body/loss discriminator."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def near(x, y, tol=1e-9):
    assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), (x, y)


def kinematics(parent, available, mass):
    if mass > available:
        return None
    recoil = (available-mass)*(available+mass)/(2*parent)
    neutrino_energy = available-recoil
    momentum = math.sqrt(max(0, (neutrino_energy-mass)*(neutrino_energy+mass)))
    near(momentum**2, recoil*(2*(parent-available)+recoil))
    return recoil, neutrino_energy, momentum


def allowed(available, mass):
    if mass >= available:
        return 0.
    return math.sqrt((1-mass/available)*(1+mass/available))


def odds_model(response, u, loss):
    # Direct probability enumeration; condition on occurrence of this branch.
    # Component index is heavy indicator plus independent discrete material loss.
    bins = [0., 0., 0.]
    total = 1-u + u*response
    for k, weight in enumerate([1-u, u*response]):
        for lost, pr in enumerate([1-loss, loss]):
            bins[k+lost] += pr*weight/total
    near(sum(bins), 1)
    return [bins[1]/bins[0], bins[2]/bins[0]]


def evaluate():
    d = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    q = 1000*d['neutral_parent_Q_keV']
    daughter = 1e6*d['unit_energy_MeV_per_u']*d['neutral_Li7_mass_u']
    parent = daughter+q
    photon = 1000*d['rest_gamma_keV']
    gamma_recoil = photon**2/(math.hypot(daughter, photon)+daughter)
    level = photon+gamma_recoil
    vacancies = d['example_hole_excitation_eV']
    available = {s+b:q-hole-exc for s, hole in vacancies.items()
                 for b, exc in [('G',0),('E',level)]}
    recoil = {k:kinematics(parent, avail, 0)[0] for k,avail in available.items()}
    primary = d['phaseIII']['central_eV']
    estimate = primary['KE']+primary['LG']-primary['KG']
    small_term = -level*(vacancies['K']-vacancies['L'])/parent
    near(recoil['LE']-recoil['KE']+recoil['KG']-recoil['LG'], small_term)
    shift = d['phaseIII']['secondary_downshift_eV']
    spread = d['phaseIII']['secondary_shift_pixel_rms_eV']
    mimic_mass = math.sqrt(2*parent*shift)
    results = {}
    masses = [('observed_3.24_eV_scale',mimic_mass)]
    masses += [(f'{m}_keV',1000*m) for m in d['candidate_masses_keV']]
    for name, mass in masses:
        true_shift = mass**2/(2*parent)
        responses = [allowed(available['K'+b], mass) for b in ['G','E']]
        relative_kin = []
        for b in ['G','E']:
            k = 'K'+b
            heavy = kinematics(parent,available[k],mass)
            if heavy is None:
                relative_kin.append(0)
            else:
                near(recoil[k]-heavy[0], true_shift)
                light = kinematics(parent,available[k],0)
                relative_kin.append(heavy[1]*heavy[2]/(light[1]*light[2]))
        og, oe = [odds_model(x,d['illustrative_mixing'],d['illustrative_loss_probability'])
                  for x in responses]
        rg,re = responses
        alpha = (og[0]-oe[0])/(rg-re)
        loss_odds = og[0]-alpha*rg
        near(alpha/(1+alpha),d['illustrative_mixing'])
        near(loss_odds/(1+loss_odds),d['illustrative_loss_probability'])
        for response,obs in zip(responses,[og,oe],strict=True):
            near(obs[1], alpha*response*loss_odds)
        if re > 0:
            ratio = re/rg
            closed_mass = math.sqrt((1-ratio**2)/(1/available['KE']**2-ratio**2/available['KG']**2))
            near(closed_mass,mass)
        results[name] = {
            'mass_keV':mass/1000,'kinematic_shift_eV_where_open':true_shift,
            'rate_factors_G_E_leading':responses,'pE_kinematic_comparison_G_E':relative_kin,
            'pure_heavy_ES_over_GS_satellite_odds':re/rg,
            'inverse_contrast_amplification':1/(rg-re),
            'first_satellite_to_main_G_E_example':[og[0],oe[0]],
            'second_satellite_to_main_G_E_holdout':[og[1],oe[1]],
            'difference_first_odds':og[0]-oe[0]}
    eta, branch = d['tag_efficiency'], d['nuclear_excited_branch']
    tag = branch*eta
    return {'parent_mass_energy_eV':parent,'level_not_photon_keV':level/1000,
            'second_recoil_eV':gamma_recoil,'representative_branch_available_eV':available,
            'first_recoil_by_shell_nuclear_branch_eV':recoil,
            'state_centres_additive_prediction_LE_eV':estimate,
            'observed_minus_prediction_eV':primary['LE']-estimate,
            'free_recoil_mixed_difference_eV':small_term,
            'pixel_rms_triangle_sum_eV':sum(d['phaseIII']['pixel_rms_eV'].values()),
            'predicted_KG_LG_full_collection_eV':{k:vacancies[k]+recoil[k+'G'] for k in vacancies},
            'satellite_mass_keV_at_plusminus_printed_rms':[
                math.sqrt(2*parent*(shift+x))/1000 for x in [-spread,spread]],
            'branch_tag_fraction_given_equal_STJ_acceptance':tag,
            'ES_probability_among_no_gamma_given_equal_acceptance':branch*(1-eta)/(1-tag),
            'benchmark_results':results}


def stable(x):
    if isinstance(x,float):
        return float(format(x,'.11g'))
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):
        return [stable(v) for v in x]
    return x


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = stable(evaluate())
    output = json.dumps(result, sort_keys=True, indent=2)
    if args.check:
        assert result == json.loads((HERE/'results.json').read_text(encoding='utf8'))
        print('2166 same-decay branch and recoil checks', hashlib.sha256(output.encode()).hexdigest()[:12])
    else:
        print(output)
