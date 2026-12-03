"""One paid spin flag jointly read with a parity-sensitive hemisphere on a third carrier."""
import hashlib
import json
import sys
from fractions import Fraction as F
from math import pi, sqrt
from pathlib import Path

import numpy as np


here=Path(__file__).resolve().parent
i2=np.eye(2)
pauli=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
z=pauli[2]
up=(i2+z)/2
singlet=np.array([0,1,-1,0])/sqrt(2)
ps=np.outer(singlet,singlet)
i8=np.eye(8)


def perm(i,j):
    order=list(range(3))
    order[i],order[j]=order[j],order[i]
    return i8.reshape(2,2,2,8).transpose(*order,3).reshape(8,8)


def pulse(i,j,theta):
    return np.cos(theta)*i8-1j*np.sin(theta)*perm(i,j)


def marginal(rho,drop):
    return np.trace(rho.reshape([2]*6),axis1=drop,axis2=3+drop).reshape(4,4)


def conjugate(u,rho):
    return u@rho@u.conj().T


def kron3(a,b,c):
    return np.kron(a,np.kron(b,c))


def solve():
    data=json.loads((here.parent/"2379"/"results.json").read_bytes())
    probs=np.array(data["four_spin_one"]["same_and_cross_sector_probabilities"])
    assert np.allclose(probs@[-2,-1,1],[1,-1.5])
    fields=[("same_group",F(0)),("blank",F(1)),("cross_group",F(5,8)),("one_blank_leaf",F(1,4))]
    g=F(3,4)
    alpha=F(4,5) # schematic only; signs below also tested with the opposite analyzing power
    transpose_ac=perm(0,2)
    en=np.diag([0,1])
    bare=np.kron(en,i2)+np.kron(i2,en)
    pay=np.eye(4)[[0,2,1,3]]
    assert np.allclose(bare@pay,pay@bare)
    wallet_high=np.diag([0,1])
    thermal=np.diag([float(g),1-float(g)])
    wt=np.kron(wallet_high,thermal)
    assert np.isclose(np.trace(conjugate(pay,wt)@np.kron(i2,en))-np.trace(wt@np.kron(i2,en)),float(g))
    paid_gate=np.kron(kron3(up,i2,i2),pay)+np.kron(kron3(i2-up,i2,i2),np.eye(4))
    summary={}
    for name,singlet_weight in fields:
        f=float(singlet_weight)
        coeff=(1-4*singlet_weight)/3
        ab=f*ps+(1-f)*(np.eye(4)-ps)/3
        inp=np.kron(ab,i2/2)
        first=conjugate(pulse(0,2,pi/4),inp)
        rand=(inp+conjugate(transpose_ac,inp))/2
        assert all(np.allclose(marginal(first,k),marginal(rand,k)) for k in range(3))
        if coeff:
            assert not np.allclose(first,rand)
        for theta,phi in ((.31,-.56),(pi/4,pi/4),(pi/4,-pi/4)):
            gen=conjugate(pulse(0,1,phi),conjugate(pulse(0,2,theta),inp))
            effective=float(coeff)*(np.sin(theta)**2*np.sin(phi)**2+
                                    np.sin(2*theta)*np.sin(2*phi)/2)
            predicted=(np.eye(4)+effective*sum(np.kron(s,s) for s in pauli))/4
            assert np.allclose(marginal(gen,1),predicted)
        arr=[]
        for initial,phi,factor in [(first,pi/4,F(3,4)),(first,-pi/4,F(-1,4)),(rand,pi/4,F(1,4))]:
            out=conjugate(pulse(0,1,phi),initial)
            ac=marginal(out,1)
            coef=coeff*factor
            assert np.allclose([np.trace(ac@np.kron(s,s)).real for s in pauli],float(coef))
            for a in [alpha,-alpha]:
                for h in (1,-1):
                    hemi=(i2+h*float(a)*z/2)/2
                    actual=float(g)*np.trace(out@kron3(up,i2,hemi)).real
                    expected=float(g*(1+h*a*coef/2)/4)
                    assert np.isclose(actual,expected)
                    # Run the actual initially-ground thermal subensemble, then count T=1.
                    charged_ground=np.kron(wallet_high,np.diag([1,0]))
                    after=conjugate(paid_gate,np.kron(out,charged_ground))
                    obs=np.kron(kron3(i2,i2,hemi),np.kron(i2,en))
                    assert np.isclose(float(g)*np.trace(after@obs).real,expected)
            arr.append(str(g*coef/4))
        summary[name]={"F":str(singlet_weight),"lambda":str(coeff),
                       "difference_positive_heat_hemispheres_divided_by_alpha_same_reverse_random":arr}
    return {"rates_given_ancestor_flag_and_all_parts_ready":summary,
            "contact_1":"AC always pi/4 of SWAP, positive bare-exchange angle pi/2",
            "contact_2":"AB pi/4 or 3pi/4 of SWAP, equal endpoint pair energies",
            "quantized_payment":"A spin-up -> independent charged wallet exchanges with thermal bit",
            "bath_ground":"3/4","positive_heat_without_angle":"3/8",
            "example_alpha_for_matrix_check_only":"4/5 and -4/5",
            "weak_carrier":"separate third real spin half; no nuclear transducer or lifetime assumed",
            "common_angular_acceptance_L1":"mean over independent spectrum and isotropic angle of efficiency*a(E)*abs(n_z)"}


if __name__=="__main__":
    payload=(json.dumps(solve(),indent=2)+"\n").encode()
    dest=here/"independent_results.json"
    if sys.argv[1:]==["--check"]:
        assert dest.read_bytes()==payload
    elif not sys.argv[1:]:
        with dest.open("xb") as output:
            output.write(payload)
    else:
        raise SystemExit("Usage: independent_check.py [--check]")
    print(hashlib.sha256(payload).hexdigest()[:12])
