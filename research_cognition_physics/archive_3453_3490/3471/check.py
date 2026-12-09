"""Four-level Raman clock, fixed-population phase ensembles, and quantum source recoil."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
D,G0,G1=P["detuning"],P["path_a"],P["path_b"]
N,RHO,SPIN_SCALE=P["atoms"],P["clock_density"],P["relative_interaction_energy"]


def matrices(phase):
    h=np.diag([0.,0.,D,D]).astype(complex)
    for a,b,g in ((2,0,G0),(2,1,G0),(3,1,G1)):
        h[a,b]=h[b,a]=g
    link=np.zeros((4,4),complex)
    link[3,0]=G1*np.exp(1j*phase)
    full=link+link.conj().T
    return h+full,1j*(link-link.conj().T),-full


def spectrum(phase):
    h,f,contact=matrices(phase)
    e,u=np.linalg.eigh(h)
    strength=np.abs(u.conj().T@f@u[:,0])**2
    bare=np.diag(u.conj().T@contact@u).real[0]
    slopes=np.diag(u.conj().T@f@u).real
    arm=abs(G0**2+G1**2*np.exp(1j*phase))
    exact=[(D-math.sqrt(D*D+4*(G0**2+G1**2+x*arm)))/2 for x in (1,-1)]
    assert np.allclose(e[:2],exact,atol=1e-12)
    read=np.diag([1.,-1.,0.,0.])
    return e,slopes,bare,strength[1:],float(abs(u[:,1].conj()@read@u[:,0])**2)


def populated(k):
    specs=[spectrum((2*j+1)*math.pi/k) for j in range(k)]
    mean_torque=-np.mean([s[1][0] for s in specs])
    assert abs(mean_torque)<1e-14
    contact=np.mean([s[2] for s in specs])
    gaps=np.array([s[0][1:]-s[0][0] for s in specs])
    weights=np.array([s[3] for s in specs])
    def response(w):
        return contact-2*np.sum(weights*gaps/(gaps*gaps-w*w))/k
    r=response(0.)
    inertia=2*np.sum(weights/gaps**3)/k
    assert r>0
    lines=[]
    for length in [0]+P["wave_lengths"]:
        q=0 if length==0 else 2*math.pi/length
        eps=4*math.sin(q/2)**2
        kz=N*(SPIN_SCALE+eps)/2+RHO*contact
        def inverse(w):
            return N*eps/2+RHO*response(w)-w*w*(N/2)**2/kz
        lo,hi=0.,min(gaps.flatten())*(1-1e-7)
        assert inverse(lo)>0 and inverse(hi)<0
        for _ in range(50):
            m=(lo+hi)/2
            if inverse(m)>0: lo=m
            else: hi=m
        lines.append({"wavelength":length,"coupled_frequency":(lo+hi)/2,
                      "bare_frequency":math.sqrt(eps*(eps+SPIN_SCALE))})
    return {"per_clock_static_mass":r,"imbalance_curvature":contact,"added_angle_inertia":inertia,
            "static_crossover_length":math.sqrt(N/(2*RHO*r)),
            "lowest_clock_line":float(gaps.min()),"stable_poles":lines}


def quantum(phase):
    s=N//2
    ref=P["reference_atoms"]//2
    m=np.arange(-s,s+1)
    dim=len(m)
    up=np.diag(np.sqrt((s-m[:-1])*(s+m[:-1]+1)*(ref-m[:-1])*(ref+m[:-1]+1))/(s*ref),-1)
    h0,_,_=matrices(phase)
    bare=h0.copy()
    bare[3,0]=bare[0,3]=0
    transfer=np.zeros((4,4),complex)
    transfer[3,0]=G1*np.exp(1j*phase)
    kinetic=np.diag(m*m*SPIN_SCALE*(1/N+1/P["reference_atoms"]))
    hop=np.kron(transfer,up)
    h=np.kron(bare,np.eye(dim))+np.kron(np.eye(4),kinetic)+hop+hop.conj().T
    levels,states=np.linalg.eigh(h)
    clamped,clock=np.linalg.eigh(h0)
    distribution=np.exp(-m*m/(4*P["m_rms_initial"]**2))
    distribution/=np.linalg.norm(distribution)
    state=np.kron(clock[:,0],distribution)
    amplitudes=states.conj().T@state
    initial_energy=float(abs(amplitudes)**2@levels)
    torque=float((state.conj()@(-1j*(hop-hop.conj().T))@state).real)
    rows=[]
    for time in P["release_times"]:
        psi=(states@(np.exp(-1j*time*levels)*amplitudes)).reshape(4,dim)
        prob=np.sum(abs(psi)**2,axis=0)
        pclock=psi@psi.conj().T
        moment=float(m@prob)
        rows.append({"time":time,"source_m":moment,"reference_m":-moment,
                     "relative_spin_energy_change":float(np.diag(kinetic)@(prob-distribution**2)),
                     "clock_ground_probability":float((clock[:,0].conj()@pclock@clock[:,0]).real),
                     "clock_purity":float(np.trace(pclock@pclock).real)})
        assert abs(prob.sum()-1)<1e-12
    return {"whole_initial_energy":initial_energy,"initial_torque":torque,"clamped_ground":clamped[0],
            "time_series":rows}


def run():
    tags={}
    for phi in P["phase_offsets"]:
        e,v,c,w,read=spectrum(phi)
        tags[str(phi)]={"gap":e[1]-e[0],"gap_slope":v[1]-v[0],"ground_torque":-v[0],
                       "excited_torque":-v[1],"differential_rail_spectral_weight":read}
    return {"clock_tags":tags,"filled_tags":{str(k):populated(k) for k in P["phase_counts"]},
            "finite_source":{str(x):quantum(x*math.pi/2) for x in (-1,1)}}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-11,rel_tol=2e-7)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    out=run()
    dest=HERE/"results.json"
    if p.parse_args().check:
        assert close(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3471 OK: joint Raman clock energies, retarded loads, finite angular reference")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
