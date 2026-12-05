"""Full finite charged Fock space, a retained external partner and paid thermal readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def annihilators(modes):
    dim=2**modes
    matrices=[]
    for j in range(modes):
        op=np.zeros((dim,dim),complex)
        for source in range(dim):
            if source & (1<<j):
                lower=(source & ((1<<j)-1)).bit_count()
                op[source^(1<<j),source]=(-1)**lower
        matrices.append(op)
    return np.asarray(matrices)


def audit():
    rng=np.random.default_rng(2810)
    modes=4
    c=annihilators(modes)
    I=np.eye(2**modes)
    def ann(x):
        return np.einsum("j,jab->ab", x.conj(), c)
    raw=rng.normal(size=(modes,modes))+1j*rng.normal(size=(modes,modes))
    h=(raw+raw.conj().T)/3
    H=sum(h[i,j]*c[i].conj().T@c[j] for i in range(modes) for j in range(modes))
    assert np.min(np.linalg.eigvalsh(h))<0<np.max(np.linalg.eigvalsh(h))
    # A fixed two-particle state entangled with a neutral three-level original partner.
    psi=rng.normal(size=(2**modes,3))+1j*rng.normal(size=(2**modes,3))
    psi[[k for k in range(2**modes) if k.bit_count()!=2],:]=0
    psi/=np.linalg.norm(psi)
    before=np.vdot(psi,H@psi).real
    old_partner=psi.conj().T@psi
    thermal=json.loads((HERE/"../../archive_2787_2802/2791/results.json").read_text(encoding="utf-8"))
    populations=[t["resulting_high_excitation"] for t in thermal["cases"].values()]
    source_errors=[]
    partner_errors=[]
    responses=[]
    maximum_g=0.
    occupations=[]
    for k in range(6):
        f=rng.normal(size=modes)+1j*rng.normal(size=modes)
        f/=np.linalg.norm(f)
        g=h@f-np.vdot(f,h@f)*f
        a,b=ann(f),ann(g)
        n=a.conj().T@a
        direct=n@H@n+(I-n)@H@(I-n)-H
        rhs=-b.conj().T@a-a.conj().T@b
        source_errors.append(float(np.linalg.norm(direct-rhs,2)))
        eigen=np.linalg.eigvalsh(direct)
        normg=np.linalg.norm(g)
        assert np.allclose([eigen[0],eigen[-1]],[-normg,normg])
        maximum_g=max(maximum_g,float(normg))
        occ=np.linalg.norm(n@psi)**2
        occupations.append(occ)
        yes=n if k<3 else I-n
        branches=[(I-yes)@psi,yes@psi]
        q=np.linalg.norm(branches[1])**2
        output=[]
        for p in populations:
            # Density of old D represented by a purification in an additional immobile pointer.
            # W starts at 1 of 0,1,2; old pointer is retained even when the flag flips.
            probs=np.zeros((2,3))
            rhoFR=np.zeros((psi.size,psi.size),complex)
            partner=np.zeros((3,3),complex)
            for act, field in enumerate(branches):
                for initial,weight in enumerate((1-p,p)):
                    final=initial ^ act
                    bank=1+initial-final
                    assert 0<=bank<=2 and bank+final==1+initial
                    probs[final,bank]+=weight*np.linalg.norm(field)**2
                    flat=field.ravel()
                    rhoFR+=weight*np.outer(flat,flat.conj())
                    partner+=weight*(field.conj().T@field)
            after=np.trace(np.kron(H,np.eye(3))@rhoFR).real
            assert abs(after-before-np.vdot(psi,rhs@psi).real)<1e-12
            partner_errors.append(float(np.linalg.norm(partner-old_partner)))
            assert abs(probs[1].sum()-p-(1-2*p)*q)<1e-12
            output.append(float(probs[1].sum()))
        responses.append(output)
    witness=sum(occupations[:3])-sum(occupations[3:])
    observed=np.mean(responses,axis=0)
    assert np.allclose(observed, [.5+(1-2*p)*witness/6 for p in populations],atol=1e-13)
    assert max(source_errors)<2e-12 and max(partner_errors)<1e-12
    return {"round":2810,"status":"PASS","charged_modes":modes,"fock_dim":2**modes,
            "fixed_charge":2,"partner_dim":3,"maximum_operator_error":max(source_errors),
            "maximum_partner_marginal_error":max(partner_errors),"largest_tested_commutator_norm":maximum_g,
            "six_effect_signed_sum":float(witness),"thermal_readout_average":[float(x) for x in observed]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=audit()
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if args.check:
        saved=json.loads(out.read_text(encoding="utf-8"))
        for key, value in result.items():
            if isinstance(value,(float,list)):
                np.testing.assert_allclose(value,saved[key],atol=2e-12,rtol=1e-10)
            else:
                assert value==saved[key]
    print("2810 independent PASS")
