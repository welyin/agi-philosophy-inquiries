"""Clock commutator on the measured, staggered four-rail material and its genuine two-site shift."""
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
ROOT=json.loads((HERE/P["band"]).read_text(encoding="utf-8"))[-1]["root"]
A=ROOT["angle"]
D=ROOT["internal_ratio"]*(math.cos(A)+math.sin(A))
MASSES=[(math.sqrt(5)+s)*D/2 for s in (-1,1)]
C=2*(math.cos(A)-3*math.sin(A))


def f(k):
    return 2*(math.cos(A)*np.sin(k)-math.sin(A)*np.sin(3*k))


def bracket(k,vec):
    k=np.asarray(k)
    q=np.linalg.norm(vec)
    plus=f(k)+f(k+vec)
    minus=f(k)+f(k-vec)
    return np.sum((plus-minus)*(plus+minus))/(8*q)


def unitary(e,v,time):
    return (v*np.exp(-1j*time*e))@v.conj().T


def chain(mass):
    length=P["ring_sites"]
    x=np.arange(length)
    q=2*math.pi*P["source_wave_index"]/length
    k=2*math.pi*P["test_wave_index"]/length
    mom=2*np.pi*np.fft.fftfreq(length)
    fourier=np.exp(1j*x[:,None]*mom[None,:])/math.sqrt(length)
    kinetic=(fourier*f(mom))@fourier.conj().T
    # Each transverse parity plane is invariant at folded transverse momentum zero.
    h=kinetic+np.diag(mass*(-1.)**x)
    cosine,sine=np.cos(q*x),np.sin(q*x)
    hf=h*(cosine[:,None]+cosine)/2
    hg=h*(sine[:,None]+sine)/2
    op=1j*(hf@hg-hg@hf)/q
    theory=np.array([bracket([z],[q]) for z in mom])
    diagonal=(fourier*theory)@fourier.conj().T
    residual=np.linalg.norm(op-diagonal,2)
    assert residual<4e-12
    # Two different Bloch momenta, both on the first positive branch; fill the negative sea in the blank.
    waves=[]
    for kz in (k,-k):
        e=math.hypot(f(kz),mass)
        internal=np.array([e+f(kz),mass])
        internal/=np.linalg.norm(internal)
        waves.append(np.exp(1j*kz*x)/math.sqrt(length)*(internal[0]+internal[1]*(-1.)**x))
    initial=(waves[0]+waves[1])/math.sqrt(2)
    eigf,vf=np.linalg.eigh(hf)
    eigg,vg=np.linalg.eigh(hg)
    eh,vh=np.linalg.eigh(h)
    sea=vh[:,eh<0]
    marker=np.exp(2j*k*x)
    def fringe(state):
        return abs(state)**2 @ marker
    goal=np.roll(initial,2)
    assert abs(np.angle(fringe(goal)/fringe(initial))/(2*k)-2)<1e-12
    calc=[]
    for count in P["pulse_pairs"]:
        dt=math.sqrt(1/(count*q*C*C))
        uf=unitary(eigf,vf,dt)
        ug=unitary(eigg,vg,dt)
        first=ug.conj().T@uf.conj().T@ug@uf
        reverse=ug@uf@ug.conj().T@uf.conj().T
        full=np.linalg.matrix_power(reverse@first,count)
        state=full@initial
        signal=fringe(state)/fringe(initial)
        blank=full@sea
        sea_work=float(np.sum(np.conj(blank)*(h@blank)).real-eh[eh<0].sum())
        calc.append({"pairs":count,"duration_per_pulse":dt,"total_duration":8*count*dt,
                     "fringe_shift_sites":np.angle(signal)/(2*k),"fringe_contrast_ratio":abs(signal),
                     "overlap_with_actual_two_site_shift":abs(np.vdot(goal,state))**2,
                     "added_particle_work":float(np.vdot(state,h@state).real-np.vdot(initial,h@initial).real),
                     "occupied_transverse_block_work":sea_work})
    return {"mass":mass,"exact_operator_residual":residual,"ideal_bracket_shift":2*bracket([k],[q])/(C*C*k),
            "finite_pulses":calc}


def run():
    axis=[]
    for q in P["finite_source_wavevectors"]:
        axis.append({"q":q,"speed_ratios":[bracket([k],[q])/(C*C*k) for k in P["independent_k"]]})
    n=np.array(P["source_direction"])
    k=np.array(P["oblique_momentum"])
    q=.2
    ob=bracket(k,q*n)
    assert abs(bracket([math.pi/2],[q]))<1e-14
    return {"c_squared":C*C,"axis":axis,"oblique":{"n":n.tolist(),"k":k.tolist(),"q":q,
            "commutator":ob,"independent_translation_generator":C*C*float(n@k)},
            "zone_boundary":{"commutator":0.,"registered_two_site_eigenvalue":-1},
            "chains":[chain(m) for m in MASSES]}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-9,rel_tol=2e-7)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=run()
    file=HERE/"results.json"
    if p.parse_args().check:
        assert close(data,json.loads(file.read_text(encoding="utf-8")))
        print("3483 OK: two archived masses, finite sine/cosine gates, staggered shift and work")
    else:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
