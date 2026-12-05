"""A locally charge-conserving compensator and a finite neutral thermal receiver."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def real(x):
    value=round(float(np.real(x)),12)
    return 0.0 if value==0 else value


def entropy(p):
    return -sum(x*np.log(x) for x in (p,1-p) if x>0)


def native_identity(k):
    dim=6
    state=np.zeros((dim,)*dim)
    for p in itertools.permutations(range(dim)):
        inv=sum(a>b for i,a in enumerate(p) for b in p[i+1:])
        state[p]=(-1)**inv/np.sqrt(math.factorial(dim))
    rng=np.random.default_rng(2506)
    mats=[]
    for n in (3,2):
        u,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
        u[:,0]/=np.linalg.det(u)
        mats.append(u)
    u=np.kron(*mats)
    def apply(axes,gate):
        v=state
        for i in axes:
            v=np.moveaxis(np.tensordot(gate,v,axes=(1,i)),0,i)
        return v
    v,w=apply(range(k),u),apply(range(k,dim),u.conj().T)
    assert np.allclose(v,w,atol=1e-12)
    return real(abs(np.vdot(v,w))**2)


def evolve(eps,G,dt,time,r,p,coherent=False):
    rho_s=np.diag([1-r,r]).astype(complex)
    if coherent:
        rho_s[0,1]=rho_s[1,0]=np.sqrt(r*(1-r))
    rho=np.kron(rho_s,np.diag([1-p,p]))
    h0=np.diag([0,eps,eps-dt,2*eps-dt])
    v=np.zeros((4,4))
    v[1,2]=v[2,1]=G
    h=h0+v
    eig,rot=np.linalg.eigh(h)
    unitary=(rot*np.exp(-1j*eig*time))@rot.conj().T
    final=unitary@rho@unitary.conj().T
    bath=np.trace(final.reshape((2,2,2,2)),axis1=0,axis2=2)
    source=np.trace(final.reshape((2,2,2,2)),axis1=1,axis2=3)
    transition=abs(unitary[1,2])**2
    assert np.isclose(transition,abs(unitary[2,1])**2)
    assert np.isclose(transition,(G**2/(G**2+(dt/2)**2))*np.sin(np.sqrt(G**2+(dt/2)**2)*time)**2)
    q=eps*(bath[1,1].real-p)
    w_on=np.trace(v@rho).real
    w_off=-np.trace(v@final).real
    d_source=(eps-dt)*(source[1,1].real-r)
    assert np.isclose(q+d_source,w_on+w_off)
    low=np.linalg.eigvalsh(bath)[0]
    extractable=eps*(bath[1,1].real-low)
    return {"transition":transition,"plus":r*(1-p)*transition,"minus":(1-r)*p*transition,
            "bath_energy":q,"source_energy":d_source,"mean_switch_work":w_on+w_off,
            "bath_end_excited":bath[1,1].real,"bath_offdiagonal_abs":abs(bath[0,1]),
            "bath_ergotropy":extractable,"bath_final_entropy":entropy(max(0,min(1,low)))}


def lens(records):
    return {k:real(v) for k,v in records.items()}


def run(c):
    prior=json.loads((HERE.parent/"2505"/"results.json").read_text(encoding="utf8"))
    k=c["old_native_positive_at_right"]
    eps=float(c["bath_gap_in_Delta"])
    w=float(F(c["old_selected_weight"]))
    delta=6*float(F(c["cross_gamma_over_Delta"]))
    assert np.isclose(-float(F(prior["endpoint_interpolated_energy_shifts"][k])),eps)
    assert np.isclose(float(F(prior["mix_sector_weight_k2"])),w)
    assert np.isclose(float(F(prior["mix_sector_shift_k2"])),delta)
    r,p=[float(F(c[s])) for s in ("source_right_probability","bath_excited_probability")]
    G=1/(2*np.sqrt(3))
    t=np.pi/(2*G)
    result={}
    ratio={}
    for typ,weights in [("additive",(1,0)),("cross",(1-w,w))]:
        bytime={}
        for key,time in [("half",t/2),("full",t)]:
            runs=[evolve(eps,G,d,time,r,p) for d in (0,delta)]
            keys=("transition","plus","minus","bath_energy","source_energy","mean_switch_work","bath_end_excited")
            compound={x:sum(z*y[x] for z,y in zip(weights,runs)) for x in keys}
            assert np.isclose(compound["plus"]/compound["minus"],1.5)
            compound["no_energy_change"]=1-compound["plus"]-compound["minus"]
            bytime[key]=lens(compound)
        result[typ]=bytime
        ratio[typ]=real(bytime["half"]["transition"]/bytime["full"]["transition"])
    assert np.isclose(result["cross"]["full"]["bath_energy"],1/5)
    assert np.isclose(result["cross"]["half"]["mean_switch_work"],1/120)
    controls={name:lens(evolve(eps,G,0,t,r,p,coherent)) for name,coherent in [("thermal_diagonal",False),("coherent_source",True)]}
    assert np.isclose(controls["coherent_source"]["bath_ergotropy"],eps*(1/np.sqrt(3)-1/3)/2)
    assert np.isclose(controls["coherent_source"]["bath_offdiagonal_abs"],np.sqrt(2)/6)
    assert np.isclose(controls["thermal_diagonal"]["bath_ergotropy"],0)
    for field in ("plus","minus","bath_energy","transition","bath_end_excited"):
        assert np.isclose(controls["thermal_diagonal"][field],controls["coherent_source"][field])
    return {"field_state_overlap_direct_six_ticket_comparison":native_identity(k),
            "group_and_field_energy_input_from_round":2505,"pulse_full_time_hbar_over_Delta":real(t),
            "finite_receiver_calorimeter":result,"half_to_full_event_rate_ratio":ratio,
            "same_energy_receipts_other_work_output":controls,
            "thermal_receiver_initial_entropy_nat":real(entropy(p)),
            "diagonal_additive_reference_entropy_production_nat":real(np.log(1.5)/12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()[:12])
