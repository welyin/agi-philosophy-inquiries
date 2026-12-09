"""Label-resolved swaps, the full orbit Hamiltonian, and a timed ring receiver."""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def orbit(p):
    seen = set()
    def cycle(start):
        seq = []
        while start not in seen:
            seq.append(start)
            seen.add(start)
            start = p[start]
        return seq
    a = cycle(0)
    if 1 in a:
        mid = a.index(1)
        key = ("AB", mid-1, len(a)-mid-1)
    else:
        key = ("A,B",len(a)-1,len(cycle(1))-1)
    rings = []
    for i in range(2,len(p)):
        if i not in seen:
            rings.append(len(cycle(i)))
    return key+(tuple(sorted(rings)),)


def partitions(n, least=1):
    if n == 0:
        yield ()
    for k in range(least,n+1):
        for rest in partitions(n-k,k):
            yield (k,)+rest


def representative(n,key):
    shape,a,b,rings=key
    next_free=iter(range(2,n+2))
    def take(k):
        return list(itertools.islice(next_free,k))
    aa,bb=[0]+take(a),[1]+take(b)
    cycles = [aa+bb] if shape=="AB" else [aa,bb]
    cycles += [take(k) for k in rings]
    p=list(range(n+2))
    for c in cycles:
        for i,j in zip(c,c[1:]+c[:1]):
            p[i]=j
    return tuple(p)


def neighbours(p):
    for i,j in itertools.combinations(range(2,len(p)),2):
        dest=list(p)
        dest[i],dest[j]=dest[j],dest[i]
        yield tuple(dest)


def orbit_hamiltonian(n):
    keys=[(shape,a,b,rings) for shape in ("A,B","AB") for a in range(n+1)
          for b in range(n-a+1) for rings in partitions(n-a-b)]
    index={k:i for i,k in enumerate(keys)}
    size=[]
    for _,_,_,rings in keys:
        stabilizer=math.prod(k**m*math.factorial(m) for k,m in Counter(rings).items())
        size.append(math.factorial(n)//stabilizer)
    counts=np.zeros((len(keys),len(keys)),dtype=int)
    for col,key in enumerate(keys):
        p=representative(n,key)
        assert orbit(p)==key
        for dest in neighbours(p):
            counts[index[orbit(dest)],col]+=1
    size=np.array(size)
    assert size.sum()==math.factorial(n+2)
    assert np.array_equal(counts*size,(counts*size).T)
    h=counts*np.sqrt(size[None,:]/size[:,None])
    return keys,index,size,h


def evolve(action, initial, time, norm_bound):
    state=initial.astype(complex).copy()
    term=state.copy()
    for j in range(1,37):
        term=(-1j*time/j)*action(term)
        state+=term
    tail=math.exp(abs(time)*norm_bound)*(abs(time)*norm_bound)**37/math.factorial(37)
    assert tail < 1e-20
    return state


def audit_system(n,a,b,time):
    keys,index,sizes,h=orbit_hamiltonian(n)
    start=index["A,B",a,b,()]
    v=np.zeros(len(keys))
    v[start]=1
    norm_bound=n*(n-1)/2
    def step(state):
        return evolve(lambda x:h@x,state,time,norm_bound)
    half=step(v)
    final=step(half)
    assert np.isclose(np.linalg.norm(final),1,rtol=0,atol=3e-14)
    if n==5:
        # Construct every labelled state and every actual elementary update.
        perms=list(itertools.permutations(range(n+2)))
        idx={p:i for i,p in enumerate(perms)}
        classes=np.array([index[orbit(p)] for p in perms])
        neighbours_idx=np.array([[idx[q] for q in neighbours(p)] for p in perms])
        np.testing.assert_array_equal(np.bincount(classes),sizes)
        all_edges=np.zeros(h.shape,dtype=int)
        for column in neighbours_idx.T:
            np.add.at(all_edges,(classes[column],classes),1)
        np.testing.assert_allclose(all_edges/np.sqrt(sizes[:,None]*sizes),h,atol=1e-14)
        labelled=evolve(lambda x:x[neighbours_idx].sum(axis=1), (classes==start)/math.sqrt(sizes[start]), 2*time,norm_bound)
        np.testing.assert_allclose(labelled,final[classes]/np.sqrt(sizes[classes]),atol=2e-15)
    results=[]
    for k in (1,2):
        end=index["A,B",a-k,b+k,()]
        ring=index["A,B",a-k,b,(k,)]
        paths=h[end,:]*h[:,start]
        joined=np.array([label[0]=="AB" for label in keys])
        shared=paths[joined].sum()
        direct=paths[ring]
        ring_micro=representative(n,keys[ring])
        micro_choices=sum(orbit(q)==keys[end] for q in neighbours(ring_micro))
        assert micro_choices==k*b
        label_record=h[ring,start]**2*micro_choices
        assert math.isclose(label_record,direct**2/b)
        assert np.isclose(direct,k*(a-k)*b)
        assert np.isclose(paths.sum(),direct+shared) and h[end,start]==0
        records=[{"active_after_A":key[1],"active_after_B":key[2],"amplitude_product":weight}
                 for key,weight in zip(keys,paths) if key[0]=="AB" and weight>0]
        echo=half.copy()
        echo[joined]*=-1
        rephased=step(echo)[end]
        gated=np.zeros_like(half)
        gated[ring]=half[ring]
        conditional=step(gated)[end]
        without_record=abs(conditional)**2 + abs(final[end]-conditional)**2
        rows={"k":k,"emit":h[ring,start],"absorb":h[end,ring],"via_selected_ring":direct,
              "via_double_marker":shared,"double_marker_intermediates":records,
              "all_swap_products":paths.sum(),"time_per_pulse":time,"initial_to_final_free_probability":abs(final[end])**2,
              "pi_double_marker_phase_probability":abs(rephased)**2,
              "ring_midpoint_record_and_final_joint_probability":abs(conditional)**2,
              "midpoint_yes_no_unread_final_probability":without_record,
              "free_small_time_over_t4":4*paths.sum()**2,
              "echo_small_time_over_t4":4*direct**2,
              "joint_small_time_over_t4":direct**2,
              "selected_ring_orbit_size":int(sizes[ring]),
              "resolved_microstate_then_any_final_orbit_small_time_over_t4":label_record,
              "resolved_microstate_then_pure_final_small_time_over_t4":direct**2/sizes[ring]}
        results.append(rows)
    return {"active_sites":n,"permutations":math.factorial(n+2),"orbits":len(keys),
            "H_norm_upper":norm_bound,"transfers":results}


def propagator(h,t):
    eig,basis=np.linalg.eigh(h)
    return (basis*np.exp(-1j*t*eig))@basis.conj().T


def travelling_ring():
    L=12
    hop=.5
    coupling=.001
    dwell=3.
    pulse_length=1.
    left,right=L,L+1
    rows=[]
    for k in (1,2):
        emit=(4-k)*math.sqrt(k)
        collect=6*math.sqrt(k)
        gap=.5+.5*k
        ring=(gap+2*hop)*np.eye(L)-hop*(np.roll(np.eye(L),1,axis=0)+np.roll(np.eye(L),-1,axis=0))
        mid=np.eye(L+2,dtype=complex)
        mid[:L,:L]=propagator(ring,dwell)
        U=np.zeros((L+2,L+2))
        U[left,0]=U[0,left]=coupling*emit
        first=propagator(U,pulse_length)
        for distance in (1,2,3):
            V=np.zeros_like(U)
            V[right,distance]=V[distance,right]=coupling*collect
            second=propagator(V,pulse_length)
            amp=(second@mid@first)[right,left]
            reverse=(first@mid@second)[right,left]
            exact=-math.sin(coupling*emit*pulse_length)*math.sin(coupling*collect*pulse_length)*mid[distance,0]
            assert abs(amp-exact)<2e-16 and abs(reverse)<2e-16
            reciprocal=(first@mid@second)[left,right]
            assert abs(amp-reciprocal)<2e-16
            rows.append({"k":k,"distance":distance,"dwell_time":dwell,"gate_time":pulse_length,
                         "amplitude_real":amp.real,"amplitude_imag":amp.imag,
                         "delivery_probability":abs(amp)**2,"reversed_gates_same_end_probability":abs(reverse)**2})
    return rows


def run():
    small=audit_system(5,3,2,.02)
    large=audit_system(10,4,6,.01)
    # A second physical allocation with the two endpoint populations interchanged.
    keys,indices,_,h=orbit_hamiltonian(10)
    def emit(a,b,k):
        return h[indices["A,B",a-k,b,(k,)],indices["A,B",a,b,()]]
    double=(emit(6,4,2)/emit(4,6,2))/(emit(6,4,1)/emit(4,6,1))
    assert math.isclose(double,6/5)
    return {"labelled_small_system":small,"ten_active_sites":large,
            "coherent_emission_double_ratio":double,"timed_local_delivery":travelling_ring()}


def same(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
    if isinstance(b,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-9,abs_tol=1e-18)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=run()
    path=HERE/"independent_results.json"
    if args.check:
        assert same(json.loads(path.read_bytes()),output)
        print("3329 labelled swaps, full orbit interference and timed delivery checked")
    else:
        path.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
