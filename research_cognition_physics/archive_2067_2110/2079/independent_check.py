"""A physical sign on each chord, and a positive-time, target-marked local return."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evolve(h, time):
    ew, ev = np.linalg.eigh(h)
    return (ev * np.exp(-1j*time*ew)) @ ev.conj().T


def sign_average_grid():
    """Six shortest paths on a 3x3 grid, unitary but noncommuting 3-state edges."""
    eye = np.eye(3, dtype=complex)
    phase = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    shift = np.roll(eye,1,axis=0)
    adj = {}
    chords = []
    for i,j in itertools.product(range(3), repeat=2):
        if i<2:
            e=((i,j),(i+1,j))
            adj[e]=(0.7+0.05*j)*np.linalg.matrix_power(phase,i+j+1)@shift
        if j<2:
            e=((i,j),(i,j+1))
            adj[e]=(0.8+0.03*i)*np.linalg.matrix_power(shift,i+1)@phase
            if i:
                chords.append(e)
    words=[]
    for order in itertools.combinations(range(4),2):
        pos=(0,0)
        word=[]
        for k in range(4):
            step=(pos[0]+1,pos[1]) if k in order else (pos[0],pos[1]+1)
            word.append((pos,step))
            pos=step
        words.append(word)
    assert len({tuple(e in w for e in chords) for w in words})==len(words)==6
    p=np.array([1,1j,1],dtype=complex)/math.sqrt(3)
    weights=[]
    amplitudes=[]
    for word in words:
        a=eye
        for e in word:
            a=adj[e]@a
        a=p.conj()@a
        amplitudes.append(a)
        weights.append(np.vdot(a,a).real)
    total=0.
    for signs in itertools.product([-1,1],repeat=len(chords)):
        values=dict(zip(chords,signs))
        wsum=sum(math.prod(values.get(e,1) for e in word)*a for word,a in zip(words,amplitudes))
        total+=np.vdot(wsum,wsum).real
    total/=2**len(chords)
    assert abs(total-sum(weights))<1e-12
    return dict(shortest_paths=len(words),independent_chords=len(chords),sign_averaged_squared_norm=total,
                sum_individual_squared_norms=sum(weights))


def report():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    m=cfg["internal_dimension"]
    g, delta=cfg["onsite_gap"],cfg["extra_target_gap"]
    assert m==9 and g==0.5 and delta==1 and cfg["mirror_edge"]==[2,3]
    a,b=cfg["source"],cfg["target"]
    phi=np.eye(3).reshape(9)/math.sqrt(3)
    proj=np.outer(phi,phi)
    ident=np.eye(m)
    mark=np.kron(np.diag([0,0,0,1]),-delta*proj)
    onsite=np.kron(np.eye(4),-g*proj)
    # Nine columns are the A port's complete Schmidt support; the one return test
    # includes its untouched partner through the normalized trace of the AA block.
    ports=np.zeros((4*m,m))
    ports[a*m:(a+1)*m]=ident
    parity=np.kron(np.diag([1,-1,-1,1]),ident)
    outputs={}
    for species,t in enumerate(cfg["two_port_hoppings"]):
        rows={}
        for tau in [2.5*np.pi,2*np.pi]:
            wait=8*np.pi-2*tau-np.pi
            returns=[]
            initial_moments=[]
            for setting in [1,-1]:
                base=setting*((-1)**species)
                graph=np.zeros((4,4))
                for u,v in cfg["common_bonds"]:
                    graph[u,v]=graph[v,u]=-t*(base if [u,v]==cfg["mirror_edge"] else 1)
                h=onsite+np.kron(graph,ident)
                h_marked=h+mark
                moments=[]
                for k in range(6):
                    change=np.linalg.matrix_power(h_marked,k)-np.linalg.matrix_power(h,k)
                    moments.append(np.trace(ports.T@change@ports).real/m)
                assert max(abs(v) for v in moments[:5])<5e-13
                assert abs(moments[5]+delta*t**4*(1+base)**2/m)<2e-12
                initial_moments.append(moments[5])
                step=evolve(h,tau)
                held=evolve(onsite+mark,np.pi)
                compensated=evolve(onsite,wait)
                echo=compensated@parity@step@held@parity@step
                amplitude=np.trace(ports.T@echo@ports)/m
                p=math.sin(t*tau)**4 if base==1 else 0.
                assert abs(amplitude-(1-2*p/m))<2e-13
                returns.append(abs(amplitude)**2)
            rows[str(tau/np.pi)]=dict(setting_return_probabilities=returns,
                                         mean_return_probability=sum(returns)/2,
                                         marked_static_fifth_moments=initial_moments)
        outputs[str(t)]=rows
    rates=[[outputs[str(t)][str(val)]["mean_return_probability"] for t in cfg["two_port_hoppings"]]
           for val in [2.5,2.0]]
    gaps=[rates[0][1]-rates[0][0],rates[1][0]-rates[1][1]]
    displacement=0.02
    systematic=2*0.01+math.sqrt(3)/6*sum(cfg["two_port_hoppings"])*displacement
    confidence=0.05
    count_margin=2*math.sqrt(math.log(8/confidence)/(2*1000))
    assert min(gaps)>systematic+count_margin
    result=dict(diamond=outputs,common_finish_time_over_pi=8,minimum_ideal_ordering_gap=min(gaps),
                minimum_gap_after_clock_and_other_systematics=min(gaps)-systematic,
                simultaneous_95_percent_count_margin_at_1000_per_batch=count_margin,
                independent_grid=sign_average_grid())
    def rounded(x):
        if isinstance(x,dict): return {k:rounded(v) for k,v in x.items()}
        if isinstance(x,list): return [rounded(v) for v in x]
        if isinstance(x,int): return x
        return 0.0 if abs(x)<5e-12 else round(float(x),11)
    return rounded(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=report()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
