"""Check the isospectral physical placements and the actual heralded channel."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
cfg=json.loads((here/"inputs.json").read_bytes())
material=json.loads((here/cfg["static_parent"]).read_bytes())
jr=material["rung_exchange_K"]
jl=material["leg_exchange_K"]


def bonds(size,step):
    edges=[]
    for i in range(size):
        edges.append((2*i,2*i+1,jr))
        for leg in (0,1):
            edges.append((2*i+leg,2*((i+step)%size)+leg,jl))
    return edges


def sector(size,step,spin_down):
    words=[sum(1<<n for n in sites) for sites in itertools.combinations(range(2*size),spin_down)]
    index={w:i for i,w in enumerate(words)}
    total=np.zeros((len(words),len(words)))
    for j,word in enumerate(words):
        for a,b,jij in bonds(size,step):
            opposite=((word>>a)^(word>>b))&1
            total[j,j]+=jij*(.25-.5*opposite)
            if opposite:
                total[index[word^(1<<a)^(1<<b)],j]+=jij/2
    return words,total


def wrapped_walk(size,step,target,time):
    # Sum Taylor coefficients only after the walk can actually arrive at the named site.
    real=[]
    imag=[]
    for length in range(100):
        paths=sum(math.comb(length,right) for right in range(length+1)
                  if ((2*right-length)*step-target)%size==0)
        if paths:
            term=(-1j)**length*(time/2)**length*paths/math.factorial(length)
            real.append(term.real)
            imag.append(term.imag)
    return complex(math.fsum(real),math.fsum(imag))


def compute():
    size=cfg["N"]
    assert math.gcd(3,size)==1
    # A genuinely interacting two-down-spin sector, not just one-particle dispersion.
    words,mat1=sector(5,1,2)
    _,mat3=sector(5,3,2)
    def permute(word):
        return sum(((word>>(2*i+l))&1)<<(2*((3*i)%5)+l) for i in range(5) for l in range(2))
    mapped=[words.index(permute(w)) for w in words]
    assert np.allclose(mat3[np.ix_(mapped,mapped)],mat1)
    assert np.allclose(np.linalg.eigvalsh(mat1),np.linalg.eigvalsh(mat3))
    even_odd=np.array([[1,1],[1,-1]])/np.sqrt(2)
    leg_evolution=even_odd@np.diag(np.exp(-1j*np.array([1,-1])*jr/(2*jl)))@even_odd.T
    rows=[]
    q=2*np.pi*np.arange(size)/size
    for step in cfg["leg_steps"]:
        hop=step*np.arange(size)%size
        assert len(np.unique(hop))==size
        for target in (1,3):
            distance=min(k for k in range(size+1) if target in ((step*k)%size,(-step*k)%size))
            amp=wrapped_walk(size,step,target,1.)
            fourier=np.mean(np.exp(1j*q*target-1j*np.cos(step*q)))
            assert abs(amp-fourier)<2.e-14
            rem=1/math.factorial(distance)/(1-1/(distance+1))
            assert abs(amp)<=rem+1.e-16
            trans=amp*leg_evolution
            assert np.max(np.abs(leg_evolution.conj().T@trans-amp*np.eye(2)))<2.e-15
            rows.append(dict(leg_step=step,detector_rung=target,minimum_hops=distance,
                             probability=float(format(abs(amp)**2,".12g")),
                             rigorous_tail_probability_ceiling=float(format(min(1.,rem**2),".12g"))))
    assert rows[0]["probability"]>.19 and rows[2]["probability"]<1.e-40
    assert rows[1]["probability"]<.001 and rows[3]["probability"]>.19
    qtest=np.pi*cfg["spectral_q_over_pi"]
    energies={}
    for step in cfg["leg_steps"]:
        center=cfg["field_energy_K"]-jr/2-jl+jl*np.cos(step*qtest)
        energies[str(step)]=[round(float(center+j*jr/2),9) for j in [-1,1]]
    separation=np.sqrt(2)*jl
    assert np.isclose(energies["1"][0]-energies["3"][0],separation)
    assert np.isclose(jr+2*jl,material["saturation_field_energy_K"])
    return dict(round=2447,ring_size=size,states_in_small_interacting_crosscheck=len(words),
                specified_single_leg_flip_mean_energy_K=round(cfg["field_energy_K"]-jr/2-jl,9),
                finite_window_ps=round(cfg["hbar_over_kB_ps_K"]/jl,9),
                fixed_address_routes=rows,two_parity_energies_K=energies,
                wavevector_line_shift_meV=round(separation*cfg["meV_per_K"],9),
                half_separation_meV=round(separation*cfg["meV_per_K"]/2,9))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(compute(),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    out=here/"results.json"
    if args.check or out.exists():
        assert out.read_bytes()==raw
    else:
        with out.open("xb") as stream:
            stream.write(raw)
    print("2447 primary",hashlib.sha256(raw).hexdigest()[:12])

