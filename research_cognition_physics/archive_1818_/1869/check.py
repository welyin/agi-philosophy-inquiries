"""Clausius deficit for an actual paid, heralded thermal contact and noisy logs."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def relative_integrand(x):
    """(1+x)log(1+x)-x, with both singular and near-equilibrium cases."""
    if x == -1:
        return 1.0
    if abs(x) < .02:
        return x*x*sum((-x)**j/((j+1)*(j+2)) for j in range(12))
    return (1+x)*math.log1p(x)-x


def group_deficit(size, p, fire):
    return sum(math.comb(size,j)*p**j*(1-p)**(size-j)
               * relative_integrand(fire*(j/(size*p)-1)) for j in range(size+1))


def statistics(p, beta_gap, sectors):
    # Each row describes a readable tag, the posterior firing rate, and
    # the number of equally probable possible addresses when it fires.
    assert abs(sum(prob for prob, _, _ in sectors)-1) < 1e-12
    rate = sum(prob*fire for prob, fire, _ in sectors)
    coincidence = sum(prob*fire*fire/n for prob, fire, n in sectors)
    deficit = sum(prob*group_deficit(n,p,fire) for prob,fire,n in sectors)
    lower, upper = (1-p)*coincidence/2, (1-p)*coincidence/p
    assert lower-1e-13 <= deficit <= upper+1e-13
    beta_heat = rate*beta_gap*(1-p)
    return dict(fire=rate, paired_coincidence=coincidence, deficit_nats=deficit,
                relative_to_beta_heat=deficit/beta_heat, entropy_change_nats=beta_heat-deficit)


def arbitrary_tag_test(p):
    # Build the complete initial and final classical experiments by actual swaps.
    # The initial public tag can correlate with both the decision and the address.
    route_weights = np.array([[.21,.12,.03,.04], [.05,.02,.15,.09], [.18,.04,.01,.06]])
    allocations = route_weights.copy()
    old = np.array([p**sum(bits)*(1-p)**(3-sum(bits)) for bits in product((0,1),repeat=3)])
    final = np.zeros((3,8))
    for k, bits in enumerate(product((0,1),repeat=3)):
        for j in range(4):
            out = list(bits)
            if j:
                out[j-1] = 1
            idx = 4*out[0]+2*out[1]+out[2]
            final[:,idx] += old[k]*allocations[:,j]
    prior = allocations.sum(axis=1)
    assert abs(prior.sum()-1)<1e-14
    gamma = allocations[:,1:].sum()
    coin = 0.
    post_exp = 0.
    entropy_change = 0.
    for n, prob in enumerate(prior):
        w = allocations[n,1:]/prob
        actual = final[n]/prob
        predicted = old*np.array([1+np.dot(w,np.array(bits)/p-1) for bits in product((0,1),repeat=3)])
        assert np.allclose(predicted,actual,rtol=0,atol=1e-14)
        coin += prob*np.dot(w,w)
        post_exp += prob*np.dot(actual,np.log(actual/old))
        entropy_change += prob*(np.dot(old,np.log(old))-np.dot(actual,np.log(actual)))
    beta_heat = math.log((1-p)/p)*gamma*(1-p)
    assert abs(beta_heat-entropy_change-post_exp)<1e-14
    assert (1-p)*coin/2 <= post_exp <= coin*(1-p)/p


def calculate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    depot, source, cell = [json.loads((HERE/cfg[k]).read_bytes()) for k in ('depot','payment','checked_cell')]
    p, gap, beta = depot['p'],depot['gap_KG'],depot['beta']
    assert abs(math.log((1-p)/p)-beta*gap)<1e-11
    assert abs(gap-source['source']['single_X_energy'])<1e-10
    assert abs(p-cell['retuned']['populations_before_after'][0])<1e-11
    arbitrary_tag_test(p)
    n = cfg['base_size']
    full = group_deficit(n,p,1.)
    old = next(row for row in depot['rows'] if row['size']==n)
    assert abs(full-old['clausius_deficit_nats']) < 1e-11
    rows = {}
    for frac in cfg['firing_probabilities']:
        r = float(Fraction(frac))
        z = r+(1-r)*.1
        menus = {
            'no_tag': [(1,r,n)],
            'address_known_before_but_trigger_hidden':[(1,r,1)],
            'trigger_visible_address_hidden':[(1-r,0,n),(r,1,n)],
            'trigger_and_address_visible':[(1-r,0,1),(r,1,1)],
            'trigger_visible_address_group_of_two':[(1-r,0,2),(r,1,2)],
            'trigger_with_ten_percent_false_positives_address_hidden':[(z,r/z,n),(1-z,0,n)],
        }
        rows[frac]={name:statistics(p,beta*gap,menu) for name,menu in menus.items()}
        assert abs(rows[frac]['trigger_visible_address_hidden']['deficit_nats']/r-full)<1e-13
    # In two-rail independent all-recorded detection the Taylor coefficient
    # agrees with the exact Pearson variance for a bounded Gibbs likelihood.
    for ntest in (1,2,8,64):
        r = 1/2**20
        leading = (1-p)/(2*p*ntest)
        assert abs(group_deficit(ntest,p,r)/r**2-leading)<3e-7
    counts = rows['1/64']
    pairs = 4096
    def at_most_two(probability):
        return sum(math.comb(pairs,j)*probability**j*(1-probability)**(pairs-j) for j in range(3))
    blind = counts['no_tag']['paired_coincidence']
    informed = counts['trigger_visible_address_hidden']['paired_coincidence']
    readout = dict(qualified_independent_pairs=pairs, threshold_at_least=3,
                   blind_false_alarm=1-at_most_two(blind),
                   informed_miss=at_most_two(informed))
    return dict(p=p, gap=gap, beta=beta, beta_heat_per_fired=beta*gap*(1-p),
                full_contact_relative_entropy_nats=full, examples=rows,
                independent_paired_tag_holdout=readout)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    check=parser.parse_args().check
    data=calculate()
    target=HERE/'results.json'
    if check:
        assert json.loads(target.read_bytes())==data
        print('1869 main PASS',hashlib.sha256(target.read_bytes()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
