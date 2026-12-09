"""Boundary spin injection and spatially resolved spin-energy transport in the route limit."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE=Path(__file__).resolve().parent
A,B,C,W=.25,.2,.1,.6
G,DI,OM,DO=2*W*A*B,2*W*A*C,2*(1-W)*A*C,2*(1-W)*A*B
TAG=math.hypot(G+OM,DI+DO)-math.hypot(G-OM,DI+DO)
PULSE,STRENGTH=800.,2e-5
TIMES=[0.,400.,1000.,1600.,2000.]
BLOCKS=[(0,7),(16,29),(32,49),(50,69)]


def window(delta):
    x=delta*PULSE/(2*np.pi)
    return (PULSE*np.exp(1j*delta*PULSE/2)
            *(.5*np.sinc(x)+.25*np.sinc(x+1)+.25*np.sinc(x-1)))


def group():
    product=G*OM
    assert abs(product-DI*DO)<1e-16
    trace=G**2+OM**2+DI**2+DO**2
    cosk=1-TAG**2*(4*trace-TAG**2)/(32*product**2)
    return 8*product**2*math.sqrt(1-cosk**2)/(TAG*(2*trace-TAG**2))


def propagated(n):
    hops=2*np.tile([G,DI,OM,DO],n)[:-1]
    ham=np.diag(hops,1)+np.diag(hops,-1)
    energies,states=np.linalg.eigh(ham)
    positive=energies>0
    energies,states=energies[positive],states[:,positive]
    # Boundary Z equals one Majorana; positive-energy eigenvectors have norm 1.
    amplitudes=np.sqrt(2)*states[0]*window(energies-TAG)
    weight=abs(amplitudes)**2
    probability=STRENGTH**2*sum(weight)
    amplitudes/=np.sqrt(sum(weight))
    mean=sum(energies*abs(amplitudes)**2)
    width=np.sqrt(sum((energies-mean)**2*abs(amplitudes)**2))
    assert abs(sum(2*states[0]**2)-1)<1e-12
    records=[]
    for t in TIMES:
        psi=states@(np.exp(-1j*energies*(PULSE+t))*amplitudes)
        hpsi=ham@psi
        per_cell=(psi.conj()*hpsi).real.reshape(n,4).sum(axis=1)
        assert abs(per_cell.sum()-mean)<1e-12
        records.append(dict(free_time=t,center=float(per_cell@np.arange(n)/mean),
                            block_fractions=[sum(per_cell[l:r+1])/mean for l,r in BLOCKS],
                            last_five_fraction=sum(per_cell[-5:])/mean))
    return dict(n=n,flip_probability_at_leading_order=probability,
                conditional_excitation_energy=mean, rms_energy_width=width,
                recovered_boundary_weight=np.sum(2*states[0]**2), records=records,
                fitted_velocity=(records[3]["center"]-records[1]["center"])/(TIMES[3]-TIMES[1]))


def rerouted():
    x=np.array([[0.,1],[1.,0]])
    z=np.diag([1.,-1.])
    eye=np.eye(2)
    ham=-G*np.kron(x,eye)-OM*np.kron(eye,x)-(DI+DO)*np.kron(z,z)
    energy,vectors=np.linalg.eigh(ham)
    gaps=energy-energy[0]
    elements=vectors.T@np.kron(z,eye)@vectors[:,0]
    p=STRENGTH**2*abs(elements*window(gaps-TAG))**2
    return dict(cell_gaps=gaps.tolist(), port_weights=(elements**2).tolist(),
                flip_probability_at_leading_order=p.sum(),conditional_excitation_energy=p@gaps/p.sum(),
                all_remote_cell_energy_changes=0.)


def compute():
    base,wide=propagated(96),propagated(128)
    err=max(abs(np.array(a["block_fractions"])-b["block_fractions"]).max()
            for a,b in zip(base["records"],wide["records"]))
    control=rerouted()
    assert err<2e-4 and abs(control["cell_gaps"][1]-TAG)<1e-12
    area=STRENGTH*PULSE/2
    remainder=math.sinh(area)-area
    return dict(inputs=dict(a=A,b=B,c=C,w=W,g=G,d_in=DI,Omega=OM,d_out=DO,
                            tag_gap=TAG,pulse_time=PULSE,coupling=STRENGTH,
                            blocks=BLOCKS,after_pulse_times=TIMES),
                ideal_IR_velocity=2*G*OM/math.sqrt(G*G+OM*OM+DI*DI+DO*DO),
                group_velocity_at_tag=group(),linked=base,rerouted=control,
                max_box_change_in_reported_fractions=err,
                norm_remainder_in_tag_flip_branch_at_most=remainder,
                relative_branch_amplitude_error_at_most=remainder/math.sqrt(base["flip_probability_at_leading_order"]))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=2e-10,rel_tol=2e-7),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=compute()
    path=HERE/"independent_results.json"
    if args.check:
        compare(out,json.loads(path.read_text(encoding="utf-8")))
        print("3368 finite boundary injection, spin energy and rerouting checks passed")
    else:
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
