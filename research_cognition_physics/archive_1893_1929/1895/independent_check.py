"""Use the licensed 27-word reversible matter converter as a two-height work test."""

import argparse
from fractions import Fraction
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent


def rank(matrix):
    rows = [[Fraction(x) for x in r] for r in matrix]
    n = 0
    for j in range(len(rows[0])):
        i = next((i for i in range(n,len(rows)) if rows[i][j]),None)
        if i is None:
            continue
        rows[i],rows[n] = rows[n],rows[i]
        pivot = rows[n][j]
        rows[n] = [x/pivot for x in rows[n]]
        for k,row in enumerate(rows):
            if k != n and row[j]:
                factor = row[j]
                rows[k] = [x-factor*y for x,y in zip(row,rows[n])]
        n += 1
    return n


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def cubic_excess(p):
    x, y, z = [q*q for q in p]
    return (x*y+y*z+z*x)/(24*(1+(x+y+z)**2/81))


def run():
    old = runpy.run_path(str(HERE.parent/'../archive_1818_1854/1840'/'check.py'))
    catalog = old['catalogue']()
    source = old['physical_inputs']()
    heights = json.loads((HERE.parent/'1894'/'results.json').read_bytes())
    physics = json.loads((HERE.parent/'../archive_1818_1854/1840'/'inputs.json').read_bytes())
    assert physics['positive_masses_scalar_dirac'] == [1,3]
    h, lapse = heights['common_work_quantum'], heights['K']
    rows, probabilities, excess = {},{},{}
    for word,(species,mode,flag) in sorted(catalog.items()):
        key = ''.join(map(str,word))
        scalar_count = 2*sum(mode) if species == 'KG' else 0
        heavy = int(species == 'Dirac')
        rows[key] = [-int(j==t) for j in word for t in (1,2)] + [scalar_count,heavy,heavy,flag]
        independent = math.prod(float(source.mean(axis=0)[1,j,j].real) for j in word)
        shared = sum(math.prod(float(m[1,j,j].real) for j in word)/len(source) for m in source)
        k = sum(j!=0 for j in word)
        assert math.isclose(independent,(5/18)**(3-k)*(1/9)**k,abs_tol=1e-12)
        probabilities[key] = [independent,shared]
        excess[key] = 2*cubic_excess(mode) if heavy else 0
    ordered = list(rows.values())
    null = [[2]*6+[1,3,3,0],[0]*7+[1,-1,0]]
    assert rank(ordered)==8 and rank(null)==2
    assert all(dot(v,n)==0 for v in ordered for n in null)
    target = [0]*6+[-6,1,1,0]
    assert [x-y-z for x,y,z in zip(rows['111'],rows['110'],rows['001'])]==target
    assert all(rank([a,b,target])>rank([a,b]) for a,b in combinations(ordered,2))
    terms = dict(zip(['111','220','110','212','211'],[1,1,-1,1,-1]))
    assert [sum(k*rows[w][j] for w,k in terms.items()) for j in range(10)]==rows['222']
    assert all(excess[w]==0 for w in terms) and excess['222']==1
    assert all(cubic_excess([p,0,0])==0 for p in [0,1.6,2.4,4])
    costs = [2,3,5,7,11,13,4,14,9,1]
    residual = {w: dot(row,costs) for w,row in rows.items()}
    assert sum(k*residual[w] for w,k in terms.items())==residual['222']==0
    assert residual['111']-residual['110']-residual['001']==dot(costs,target)==-1
    assert probabilities['212'][1]<1e-15 and probabilities['211'][1]<1e-15
    measurement_error = h/30
    endpoints = {w:{'species':catalog[tuple(map(int,w))][0], 'residual_in_work_quanta':residual[w],
                    'joint_source_weight_independent_shared':[round(x,13) for x in probabilities[w]]}
                 for w in dict.fromkeys([*terms,'001','222'])}
    return {'rank_with_source_costs_and_flag':rank(ordered),'constant_null_generators':null,
            'minimum_words_for_pair_excess':3,'pair_excess_in_work_quanta':-1,
            'holdout_linear_weights':terms,'selected_words':endpoints,
            'upper_local_competitor_energy_shift':round(h/lapse,13),
            'lower_clock_work_quantum':h,'per_word_full_work_error':round(measurement_error,14),
            'max_residual_error_six_words':round(6*measurement_error,14),
            'cubic_excess_dirac_each_upper_in_quanta':[cubic_excess(p) for p in
                        physics['two_dirac_outgoing_particle_momenta']]}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    verify=parser.parse_args().check
    result=run()
    body=json.dumps(result,indent=2)+'\n'
    path=HERE/'independent_results.json'
    if verify:
        assert result==json.loads(path.read_bytes())
    else:
        path.write_text(body,encoding='utf-8')
    print('1895 independent',hashlib.sha256(body.encode()).hexdigest()[:12])
