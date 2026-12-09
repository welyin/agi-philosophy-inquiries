"""One charged ring determines both low-frequency stiffnesses. Test the dynamic matrix element."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"inputs.json").read_bytes())
S = np.roll(np.eye(4),1,axis=0)
D = np.diag([1.,1.,-1.,-1.])


def clamped(t,p,q):
    g,k = C["electrode_charge"],C["flux_phase"]
    hop = -t*(np.exp(1j*k*q/4)*S+np.exp(-1j*k*q/4)*S.T)
    return np.linalg.eigvalsh(hop+(p*np.eye(4)-g*D)**2/2 + np.eye(4)*q*q/2)[0]


def stiffness(t):
    g,k = C["electrode_charge"],C["flux_phase"]
    electric=1-g*g/t
    magnetic=1+t*k*k/8
    frequency=np.sqrt(electric*magnetic)
    factor=np.sqrt(magnetic/electric)
    d_e=(1-electric)/electric
    d_m=(magnetic-1)/magnetic
    return {"electric":electric,"magnetic":magnetic,"frequency":frequency,"impedance_factor":factor,
            "diagonal_clock_slope":frequency*(d_e+d_m)/2,
            "pair_derivative":frequency*(d_m-d_e)/(2*np.sqrt(2))}


def oscillator(t,n):
    g,k = C["electrode_charge"],C["flux_phase"]
    a = np.diag(np.sqrt(np.arange(1,n)),1)
    x=(a+a.T)/np.sqrt(2)
    p=1j*(a.T-a)/np.sqrt(2)
    grid,basis=np.linalg.eigh(x)
    phase=(basis*np.exp(1j*k*grid/4))@basis.T
    hop=-t*(np.kron(S,phase)+np.kron(S.T,phase.conj().T))
    h=hop+np.kron(np.eye(4),np.diag(np.arange(n)+.5+g*g/2))-g*np.kron(D,p)
    energies,v=np.linalg.eigh(h)
    overlaps=np.array([np.sum(v[np.arange(4)*n+j,:],axis=0)/2 for j in range(3)])
    indices=np.argmax(abs(overlaps)**2,axis=1)
    assert len(set(indices))==3
    states=[v[:,i]*np.exp(-1j*np.angle(overlaps[j,i])) for j,i in enumerate(indices)]
    gaps=energies[indices]-energies[indices[0]]
    derivs=[np.vdot(vv,hop@vv).real for vv in states]
    pair=np.vdot(states[2],hop@states[0])
    assert abs(pair.imag)<1e-10
    return {"clock_gap":gaps[1],"two_photon_gap":gaps[2],
            "clock_gap_log_t_derivative":derivs[1]-derivs[0],
            "source_log_t_pair_matrix_element":pair.real,
            "minimum_reference_overlap_squared":min(abs(overlaps[j,i])**2 for j,i in enumerate(indices))}


def run():
    g,k=C["electrode_charge"],C["flux_phase"]
    ab,mb=g*g,k*k/8
    stationary=ab+np.sqrt(ab**2+ab/mb)
    results={}
    for label,t in (("low",C["low_hop"]),("matched",stationary),("high",C["high_hop"])):
        predicted=stiffness(t)
        assert abs((1-predicted["electric"])*(predicted["magnetic"]-1)-ab*mb)<1e-14
        d=.005
        e0=clamped(t,0,0)
        curv=[(clamped(t,d,0)+clamped(t,-d,0)-2*e0)/d**2,
              (clamped(t,0,d)+clamped(t,0,-d)-2*e0)/d**2]
        np.testing.assert_allclose(curv,[predicted["electric"],predicted["magnetic"]],rtol=8e-8)
        full=oscillator(t,16)
        for key,val in oscillator(t,22).items():np.testing.assert_allclose(val,full[key],atol=2e-10)
        step=0.0001
        fd=(oscillator(t*np.exp(step),14)["clock_gap"]-oscillator(t*np.exp(-step),14)["clock_gap"])/(2*step)
        np.testing.assert_allclose(fd,full["clock_gap_log_t_derivative"],rtol=3e-7)
        results[label]={"t":t,"clamped":predicted,"full":full}
    assert abs(results["matched"]["clamped"]["pair_derivative"])<1e-12
    lo,hi=C["low_hop"],C["high_hop"]
    for _ in range(36):
        mid=(lo+hi)/2
        if oscillator(mid,12)["source_log_t_pair_matrix_element"]>0:
            hi=mid
        else:lo=mid
    root=(hi+lo)/2
    root_result=oscillator(root,18)
    assert abs(root_result["source_log_t_pair_matrix_element"])<1e-10
    return {"static_response_product":ab*mb,"working_points":results,
            "finite_frequency_zero_hop":root,"finite_frequency_zero_results":root_result}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    else:np.testing.assert_allclose(a,b,rtol=3e-7,atol=3e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    path=HERE/"results.json"
    if parser.parse_args().check:compare(result,json.loads(path.read_bytes()))
    else:path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3256: pinned response product, finite-frequency spectrum and force zero verified")
