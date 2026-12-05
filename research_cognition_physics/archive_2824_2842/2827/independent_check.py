from pathlib import Path
import argparse
import json

import numpy as np


def test():
    # Genuine material x work embedding with an explicit switch and unknown
    # partner. The normalized energy list [0,.03,1] is the registered
    # hierarchical ratio at 1 GeV, within 1e-16.
    n=3
    ec=np.array([0.,.03,1.])
    theta=np.arcsin(np.sqrt([.30,.50,.022]))
    def plane(i,j,th,phase=1):
        r=np.eye(n,dtype=complex)
        r[i,i]=r[j,j]=np.cos(th)
        r[i,j]=np.sin(th)*phase
        r[j,i]=-np.sin(th)*phase.conjugate()
        return r
    u=plane(1,2,theta[1])@plane(0,2,theta[2],1j)@plane(0,1,theta[0])
    a=np.eye(12)[:,:3]
    b=np.eye(12)[:,[3+3*j+j for j in range(3)]]
    swap=b@u.conj().T@a.conj().T
    unit=np.eye(12)-a@a.conj().T-b@b.conj().T+swap+swap.conj().T
    np.testing.assert_allclose(unit@unit.conj().T,np.eye(12),atol=2e-15)
    def port(t,tw):
        hold=np.ones(12,complex)
        for j in range(3):
            for k in range(3):
                hold[3+3*j+k]=np.exp(-1j*t*ec[j]+1j*tw*ec[k])
        return a.T@unit.conj().T@np.diag(hold)@unit@a
    folded=port(3*np.pi,2*np.pi)
    np.testing.assert_allclose(port(3*np.pi,3*np.pi),np.eye(3),atol=3e-15)
    phi=np.eye(3).reshape(-1)/np.sqrt(3)
    out=np.kron(folded,np.eye(3))@phi
    marginal=out.reshape(3,3).conj().T@out.reshape(3,3)
    np.testing.assert_allclose(marginal,np.eye(3)/3,atol=2e-15)
    intermediate=(swap@a@u@np.ones(3)/np.sqrt(3))[3:].reshape(3,3)
    purity=float(np.trace((intermediate@intermediate.conj().T)@(intermediate@intermediate.conj().T)).real)
    assert abs(purity-1/3)<1e-14
    return dict(equal_clocks_survival=1.,foreign_partner_purity=float(np.trace(marginal@marginal).real),
                midflight_matter_purity=purity,
                distinct_clock_two_probabilities=[float(abs(folded[0,1])**2),float(abs(folded[1,0])**2)])


if __name__=="__main__":
    import sys
    d=test()
    q=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:
        old=json.loads(q.read_text(encoding="utf8"))
        for k,v in d.items():np.testing.assert_allclose(v,old[k],rtol=1e-12,atol=1e-14)
    else: q.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2827 independent: explicit 12-state energy-bank echo and retained entangled partner")
