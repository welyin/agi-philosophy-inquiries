"""Reciprocal relative-phase lock, modal residues and a transported finite-number Ramsey tag."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
N=np.array(P["numbers"])
J=np.array(P["hoppings"])
U=np.array(P["relative_interactions"])
LOCK=P["locking_energy"]
RHO=N*J/2
D=np.array([1.,-1.])


def inertia(ell):
    return (N/2)**2/(N*(U+J*ell)/2+LOCK)


def packet(length):
    q=2*math.pi/length
    ell=4*math.sin(q/2)**2
    m=inertia(ell)
    k=np.diag(RHO*ell)+LOCK*np.outer(D,D)
    normalized=k/np.sqrt(np.outer(m,m))
    poles,vec=np.linalg.eigh(normalized)
    modes=vec/np.sqrt(m[:,None])
    freq=np.sqrt(poles)
    strength=(D@modes)**2
    local=strength/poles
    exact=1/(LOCK+ell*np.prod(RHO)/sum(RHO))
    assert abs(local.sum()-exact)<1e-10
    c=math.sqrt(sum(RHO)/sum(inertia(0)))
    ratio=modes[1,0]/modes[0,0]
    tests={}
    for distance in (P["short_separation"],length//4):
        arg=q*distance
        detector=np.array([1.,-cmath.exp(1j*arg)])
        pieces=abs(detector@modes)**2/poles
        direct=np.vdot(detector,np.linalg.solve(k,detector)).real
        assert abs(sum(pieces)-direct)<1e-8
        local_to_remote=np.conj(detector@modes[:,0])*(D@modes[:,0])/poles[0]
        line={}
        for speed in (P["marker_speed"],c):
            time=distance/speed
            line[str(speed)]={"time":time,
                              "right":float(abs(1-ratio*cmath.exp(1j*(arg-freq[0]*time)))),
                              "left":float(abs(1-ratio*cmath.exp(1j*(-arg-freq[0]*time))))}
        tests[str(distance)]={"static_acoustic":pieces[0],"static_optical":pieces[1],
                              "q2_static_acoustic":q*q*pieces[0],
                              "local_drive_to_remote_acoustic_magnitude":abs(local_to_remote),
                              "flight_readout":line}
    return {"length":length,"q":q,"poles":freq.tolist(),"relative_static":exact,
            "acoustic_residue":strength[0],"relative_acoustic_fraction":local[0]/exact,
            "relative_fraction_over_q2":local[0]/(exact*q*q),"theta2_over_theta1":ratio,
            "separations":tests}


def gate(state,site,phase,lengths):
    out={}
    def add(key,amp):
        out[key]=out.get(key,0)+amp
    for key,value in state.items():
        m,bit=key[site],key[2]
        spin=lengths[site]
        step=1 if bit else -1
        rate=math.sqrt((spin+m)*(spin-m+1) if not bit else (spin-m)*(spin+m+1))/spin
        angle=math.pi*rate/4
        add(key,value*math.cos(angle))
        if rate:
            nxt=list(key)
            nxt[2]=1-bit
            nxt[site]+=step
            amp=-1j*cmath.exp(1j*phase*(1-2*bit))*math.sin(angle)
            add(tuple(nxt),value*amp)
    return out


def finite_tag(phase):
    s,r=[int(n//2) for n in N]
    weights={m:math.comb(2*s,s+m)*math.comb(2*r,r-m) for m in range(-s,s+1)}
    norm=sum(weights.values())
    state={(m,-m,0):math.sqrt(w/norm) for m,w in weights.items()}
    for site,phi in enumerate((0,phase)):
        state=gate(state,site,phi,(s,r))
    mean=np.zeros(3)
    prob=0.
    for key,a in state.items():
        assert sum(key)==0
        mean+=np.array(key)*abs(a)**2
        prob+=abs(a)**2
    assert abs(prob-1)<1e-13 and abs(sum(mean))<1e-12
    return mean.tolist()


def run():
    m=inertia(0)
    c=math.sqrt(sum(RHO)/sum(m))
    cross=(RHO[0]*m[1]-RHO[1]*m[0])/sum(m)
    fraction=cross**2/(LOCK*sum(RHO))
    waves=[packet(a) for a in P["wavelengths"]]
    assert abs(waves[-1]["relative_fraction_over_q2"]/fraction-1)<.02
    tag={str(phi):finite_tag(phi) for phi in (0,math.pi/2,math.pi)}
    return {"common_speed":c,"relative_uniform_gap":math.sqrt(LOCK*sum(1/m)),
            "relative_crossover_length":math.sqrt(np.prod(RHO)/(sum(RHO)*LOCK)),
            "local_acoustic_fraction_limit_over_q2":fraction,"waves":waves,
            "finite_pulse_mean_m1_m2_tag":tag}


def compare(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-11,rel_tol=2e-7)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    output=run()
    file=HERE/"results.json"
    if p.parse_args().check:
        assert compare(output,json.loads(file.read_text(encoding="utf-8")))
        print("3474 OK: acoustic residues, mobile reference, retarded Ramsey and finite charge return")
    else:
        file.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
