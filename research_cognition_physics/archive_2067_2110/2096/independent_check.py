"""Bidirectional address transfer and the exact activation threshold of paid stop marginals."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import product
from math import comb,log
from pathlib import Path
from runpy import run_path

import numpy as np


HERE=Path(__file__).resolve().parent


def transition(engine,bits,tag,after,outtag,kinetic,side,gap,h,d):
    channels,smat=engine['exact'](kinetic+sum(bits)*gap,h,gap,d)
    i=channels.index((tag,bits))+side*len(channels)
    j=channels.index((outtag,after))+side*len(channels)
    return abs(smat[j,i])**2


def conditional_transfer(engine,x,gap,h,d):
    cold,hot,left,right=(0,0),(1,1),(1,0),(0,1)
    first=transition(engine,left,0,cold,1,x,0,gap,h,d)
    second=transition(engine,right,1,hot,0,x+gap,0,gap,h,d)
    back1=transition(engine,hot,0,right,1,x,1,gap,h,d)
    back2=transition(engine,cold,1,left,0,x+gap,1,gap,h,d)
    np.testing.assert_allclose([first,second],[back2,back1],atol=3e-14,rtol=0)
    return first,second,first*second


def exact_ergotropy(copies):
    # Degeneracies as integers; compute the passive rearrangement of ALL microstates.
    spectrum=[]
    for full in range(copies+1):
        for single in range(copies-full+1):
            empty=copies-full-single
            multiplicity=comb(copies,full)*comb(copies-full,single)*2**single
            spectrum.append((single+2*full,12**empty*4**single,multiplicity))
    available=sorted([(p,count) for energy,p,count in spectrum],reverse=True)
    j=0
    p,left=available[j]
    best=0
    for energy,_,count in sorted(spectrum):
        while count:
            take=min(count,left)
            best+=energy*p*take
            count-=take
            left-=take
            if left==0 and j<len(available)-1:
                j+=1
                p,left=available[j]
    before=sum(e*p*n for e,p,n in spectrum)
    assert sum(p*n for e,p,n in spectrum)==21**copies
    return F(before-best,21**copies)


def run():
    c=json.loads((HERE.parent/'2095'/'inputs.json').read_bytes())
    registered=json.loads((HERE.parent/'2095'/'results.json').read_bytes())
    h,d,gap=c['contact_exchange'],c['spacing'],c['stop_gap']
    engine=run_path(str(HERE.parent/'2092'/'check.py'))
    basis=[(s,tags) for s in engine['BITS'] for tags in product(range(3),repeat=4)
           if all(s[k]+tags.count(k+1)==1 for k in (0,1))]
    assert len(basis)==21
    fs=rs=0
    fn=rn=F(0)
    for (l,lt),(r,rt) in product(basis,repeat=2):
        assert lt.count(0)>=2 and rt.count(0)>=2
        if (l,r)==((1,0),(0,1)):
            fs+=1
            fn+=F(lt.count(0),4)
        if (l,r)==((0,0),(1,1)):
            rs+=1
            rn+=F(rt.count(0),4)
    assert (fs,rs,fn,rn)==(16,12,12,12)
    first,second,eff=conditional_transfer(engine,c['low_kinetic'],gap,h,d)
    for x in (.74,.745,.755,.76):
        conditional_transfer(engine,x,gap,h,d)
    work=[exact_ergotropy(m) for m in range(1,10)]
    assert work[:8]==[0]*8
    prob_up=F(comb(9,4)*4**9,21**9)
    prob_down=F(comb(9,4)*12**5,21**9)
    assert work[8]==prob_up-prob_down
    contraction=registered['block_TV_contraction_up']
    blocks=next(k for k in range(1,100) if 18*contraction**k<work[8])
    return dict(effective_inverse_temperature_per_J_given_B=[round(log(3)/gap,8),round(log(4)/gap,8)],
        registered_energies=[c['low_kinetic'],c['tagged_kinetic']],
        forward_transmission_probabilities=[round(first,11),round(second,11)],
        common_two_contact_efficiency=round(eff,11),
        per_direction_full_source_fractions={
            'known_neutral_forward':round(eff*fs/441,11),'known_neutral_reverse':round(eff*rs/441,11),
            'first_uniform_slot_forward':round(eff*float(fn)/441,11),
            'first_uniform_slot_reverse':round(eff*float(rn)/441,11)},
        exact_ergotropy_in_gaps=[str(u) for u in work],
        nine_copy_battery=dict(up=float(f'{float(prob_up):.10g}'),down=float(f'{float(prob_down):.10g}'),
            mean_gain_J=float(f'{float(work[-1])*gap:.10g}'),
            sufficient_collisions_per_independent_inventory=blocks*registered['block_steps'],
            sufficient_gain_lower_in_gaps=float(f'{float(work[-1])-18*contraction**blocks:.8g}')),
        two_source_preparation_112_TV_upper=round(2*registered['guaranteed_TV_at_most'],10))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    target=HERE/'independent_results.json'
    data=(json.dumps(run(),indent=2)+'\n').encode()
    if parser.parse_args().check:
        if data!=target.read_bytes():
            raise SystemExit('two-stock transfer or passive rearrangement differs')
    else:
        target.write_bytes(data)
    print('2096 two-stock transfer',hashlib.sha256(data).hexdigest()[:12])
