"""Closed three-flip finite-ring collision and work of a conditional exchange port."""
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


def run(L=37,U=24.):
    momentum=2*np.pi*6/L
    all_states=[sum(1<<x for x in s) for s in itertools.combinations(range(L),3)]
    mapping={}
    reps=[]
    mask=(1<<L)-1
    for state in sorted(all_states):
        if state in mapping:
            continue
        item=state
        for d in range(L):
            mapping[item]=(len(reps),d)
            item=((item<<1)&mask)|(item>>(L-1))
        assert item==state
        reps.append(state)
    n=len(reps)
    assert L*n==len(all_states)
    hopping=np.zeros((n,n),complex)
    contact=np.zeros_like(hopping)
    adjacent=np.zeros(n)
    touch=np.zeros(n)
    for col,s in enumerate(reps):
        for i in range(L):
            j=(i+1)%L
            a,b=(s>>i)&1,(s>>j)&1
            adjacent[col]+=a*b
            if a==b:
                continue
            target=s^(1<<i)^(1<<j)
            row,d=mapping[target]
            phase=np.exp(-1j*momentum*d)
            hopping[row,col]+=phase
            if ((s>>((i-1)%L))&1) and ((s>>((i+2)%L))&1):
                contact[row,col]+=phase
                touch[col]+=1
    np.testing.assert_allclose(hopping,hopping.conj().T,atol=8e-14)
    np.testing.assert_allclose(contact@contact,np.diag(touch),atol=8e-14)
    h0=-hopping-U*np.diag(adjacent)
    h1=h0+.5*contact
    def eig(h):
        w,v=np.linalg.eigh(h)
        return lambda a,t: v@(np.exp(-1j*w*t)*(v.conj().T@a))
    free,changed=eig(h0),eig(h1)
    state=np.zeros(n,complex)
    for r in range(-14,-5):
        coeff=np.cos(np.pi*(r+10)/10)**2*np.exp(1j*momentum*r)
        row,d=mapping[3|(1<<(r%L))]
        state[row]+=coeff*np.exp(-1j*momentum*d)
    state/=np.linalg.norm(state)
    def avg(v,h):
        return float(np.vdot(v,h@v).real)
    def data(v):
        pop=abs(v)**2
        c=avg(v,contact)
        w=pop@touch
        assert abs(c)<=w+1e-12
        return dict(touch_probability=w, conditioned_exchange_generalized_force=c,
                    positive_negative_zero_force_probabilities=[(w+c)/2,(w-c)/2,1-w],
                    hopping_energy=-avg(v,hopping), binding_term=-U*(pop@adjacent),
                    two_one_zero_adjacent_bonds=[sum(pop[adjacent==a]) for a in [2,1,0]])
    initial=avg(state,h0)
    rows=[]
    for start in [0.,3.,5.,7.,12.]:
        v=free(state,start)
        before=data(v)
        duration=1.
        after=changed(v,duration)
        on=avg(v,.5*contact)
        off=avg(after,-.5*contact)
        gained=avg(after,h0)-initial
        assert abs(on+off-gained)<1e-11 and abs(avg(v,h0)-initial)<1e-11
        rows.append(dict(start=start,undisturbed=before,work_on=on,work_off=off,
                         net_drive_work=gained,
                         after_restore=data(after)))
    return dict(sites=L,flips=3,dimension_in_momentum_sector=n,
                momentum=momentum,U=U,initial_energy=initial,
                relative_center=-10, pulse_duration=1.,gamma_during_pulse=.5,
                rows=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=1e-10,rel_tol=2e-9), (a,b)


if __name__=='__main__':
    file=Path(__file__).with_name('independent_results.json')
    result=run()
    if sys.argv[1:]==['--check']:
        compare(result,json.loads(file.read_text(encoding='utf-8')))
        print('3561 independent OK')
    elif not sys.argv[1:]:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    else:
        raise SystemExit('use --check or no argument')
