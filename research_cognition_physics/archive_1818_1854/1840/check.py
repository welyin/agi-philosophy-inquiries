"""A reversible three-source vacuum converter and a shared-sign species holdout."""

from argparse import ArgumentParser
from itertools import product
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'inputs.json').read_bytes())
WORDS=list(product(range(3),repeat=CFG['ring_count']))


def equal(a,b):
    np.testing.assert_allclose(a,b,atol=9e-11,rtol=0)


def count(word):
    return sum(t!=0 for t in word)


def shell(n):
    target=2*n*n-9
    for x in range(math.isqrt(max(0,target))+1):
        for y in range(math.isqrt(target-x*x)+1 if target>=x*x else 0):
            rest=target-x*x-y*y
            z=math.isqrt(rest)
            if z*z==rest:
                return [x,y,z]
    return None


def physical_inputs():
    native=runpy.run_path(str(HERE/CFG['field_source']))
    gamma,live,old,h,t,_,_=native['prep']()
    u=old['unitary'](h,CFG['boundary_clock_in_old_full_durations']*t)
    m=json.loads((HERE/CFG['mass_registration']).read_bytes())['parameters']
    assert m['tag'].startswith('two degenerate neutral Dirac')
    sigma=np.diag([.25,.25,.1,.1,.1,.1,.1])
    # The old unitary maps the native actual field to vacuum/bright/dark.
    basis=runpy.run_path(str(HERE/CFG['scalar_source']))['converter']()
    sign_rows=[]
    for sign in (-1,1):
        field=gamma+sign*(live-gamma)
        state=u@np.kron(field,sigma)@u.conj().T
        rotate=np.kron(basis,np.eye(7))
        grouped=(rotate@state@rotate.conj().T).reshape(3,7,3,7)
        rows=np.array([np.trace(grouped[:,sec,:,sec],axis1=1,axis2=3)
                       for sec in (slice(0,2),slice(2,7))])
        # Prior converter includes the known full-swap phases; joint counts are invariant.
        equal(rows[1].diagonal().real,[5/18,(1+sign)/9,(1-sign)/9])
        for row in rows:
            equal(np.sum(row.diagonal()[1:]),2/9)
        sign_rows.append(rows)
    return np.array(sign_rows)


def catalogue():
    slots={}
    for k in (1,2):
        selected=[w for w in WORDS if count(w)==k]
        configs=[z for z in product(range(k+1),repeat=3) if sum(z)==k]
        assert len(selected)==2*len(configs)
        for idx,w in enumerate(selected):
            slots[w]=('KG',configs[idx//2],idx%2)
    mixed=[w for w in WORDS if count(w)==3 and len(set(w))>1]
    for i,w in enumerate(mixed):
        slots[w]=('KG',tuple(CFG['mixed_triple_scalar_occupations'][i//2]),i%2)
    for label,p in enumerate(CFG['two_dirac_outgoing_particle_momenta'],1):
        slots[(label,)*3]=('Dirac',tuple(p),0)
    slots[(0,0,0)]=('vac',(0,0,0),0)
    assert len(set(slots.values()))==len(WORDS)
    gap=2*math.sqrt(2)
    # Use normalized Fock occupations, plus one neutral memory, as output basis.
    # The vacuum is shared by the two code lists. Nonvacuum sources and complete
    # field outputs are mutually orthogonal; unlisted Fock states carry identity.
    size=2*len(WORDS)-1
    h=np.zeros((size,size))
    energies=np.zeros(size)
    images=np.zeros((size,len(WORDS)),complex)
    images[0,0]=1
    for i,w in enumerate(WORDS[1:],1):
        species,labels,_=slots[w]
        target=i+len(WORDS)-1
        h[target,i]=h[i,target]=1
        energies[i]=gap*count(w)
        energies[target]=(gap*sum(labels) if species=='KG' else
                          2*math.sqrt(9+sum(v*v for v in labels)))
        def clock_energy(s):
            zz=1/(1+2*s)
            if species=='KG':
                return gap*sum(labels[:2])+2*labels[2]*math.sqrt(1+zz)
            return 2*math.sqrt(9+labels[0]**2+labels[1]**2+zz*labels[2]**2)
        step=1e-5
        clock_read=(clock_energy(-step)-clock_energy(step))/(2*step*gap)
        expected=labels[2]/2 if species=='KG' else labels[2]**2/6
        assert abs(clock_read-expected)<2e-9
        images[target,i]=-1j
    equal(energies[:,None]*h,h*energies[None,:])
    u=np.eye(size)-1j*h-h@h
    equal(u.conj().T@u,np.eye(size))
    equal(u[:,:len(WORDS)],images)
    equal(images.conj().T@images,np.eye(len(WORDS)))
    return slots


def evaluate(source,router):
    report={}
    for contract in ('independent','shared'):
        entries=[(np.mean(source,axis=0),1)] if contract=='independent' else [(r,.5) for r in source]
        emission=excited=total_e=isotropic=triple_six=triple_direction=0.
        grouped=np.zeros((2,2,2,2,2,2))
        for flags in product(range(2),repeat=3):
            for word in WORDS:
                prob=sum(wt*math.prod(rows[j,v,v].real for j,v in zip(flags,word))
                         for rows,wt in entries)
                grouped[flags+tuple(int(x>0) for x in word)]+=prob
                k=count(word)
                species,momentum,_=router[word]
                total_e+=k*prob
                if species=='Dirac':
                    emission+=prob
                if k==3:
                    excited+=prob
                # V sum_i T_ii / kappa, all opposite, physical states normalized.
                trace=(k/2 if species=='KG' else sum(x*x for x in momentum)/6)
                isotropic+=prob*trace
                if flags==(1,1,1) and k==3:
                    if species=='Dirac':
                        triple_six+=prob
                        zz=momentum[2]**2/6
                    else:
                        zz=momentum[2]/2
                    triple_direction+=prob*zz
        # Every one of the 64 flag/energy words shares the same independent law.
        for flags in product(range(2),repeat=3):
            for exc in product(range(2),repeat=3):
                equal(grouped[flags+exc],math.prod((2/9 if v else 5/18) for v in exc))
        equal(grouped.sum(),1)
        equal(total_e,4/3)
        equal(isotropic,total_e/2)
        expected=2 if contract=='independent' else 8
        equal(triple_six,expected/729)
        equal(triple_direction,expected/(729*12))
        report[contract]={k:round(v,12) for k,v in
            {'probability_Dirac':emission,'all_three_excited':excited,
             'mean_energy_in_gaps':total_e,'integrated_spatial_trace_in_gaps':isotropic,
             'Dirac_and_three_six_flags':triple_six,
             'weighted_Tzz_three_six_flags_three_excitations':triple_direction}.items()}
    return report


def simultaneous(router):
    # Additional source digit preserved in degenerate register (0,1,2).
    # Fixed-energy, normalized pair shifts in the same already populated Fock box.
    states=set()
    for three, (kind,labels,mem) in router.items():
        dmomentum=labels if kind=='Dirac' else None
        kg=np.array(labels if kind=='KG' else [0,0,0])
        for fourth in (0,1,2):
            new=kg.copy()
            if fourth:
                new[fourth-1]+=1
            energy=(3 if dmomentum else 0)+int(new.sum())
            assert energy==count(three)+int(fourth!=0)
            target=(dmomentum,tuple(new),mem,fourth)
            assert target not in states
            states.add(target)
    assert len(states)==81
    return len(states)


def run():
    through=CFG['brute_shells_through_N']
    found={i:shell(i) for i in range(1,through+1)}
    assert all((p is not None)==(i>=3 and i%2==1) for i,p in found.items())
    router=catalogue()
    return {'shell_range':through,'first_shell_witnesses':{str(k):found[k] for k in range(1,10)},
            'input_sector_dimensions':[sum(count(w)==i for w in WORDS) for i in range(4)],
            'least_neutral_memory_dimension_for_named_catalogue':2,
            'phase_sign_models':evaluate(physical_inputs(),router),
            'injective_four_cell_same_event_code_dimension':simultaneous(router),
            'flagged_direction_gap_in_kappa_units':'1/1458',
            'complete_boundary_and_energy_histories_compared':64}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=run()
    path=HERE/'results.json'
    if args.check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit('1840 results differ')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(result,indent=2)+'\n')
    print('1840 PASS',hashlib.sha256(path.read_bytes()).hexdigest()[:12])
