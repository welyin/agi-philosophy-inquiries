"""Site-basis finite kicks, signed cross-noise and a line-matched stationary preparation."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def evolution(generator):
    """Matrix exponential using a directly summed Taylor series in the site basis."""
    result = np.eye(len(generator),dtype=complex)
    term = result.copy()
    for order in range(1,90):
        term = term @ generator / order
        result += term
        if np.linalg.norm(term,ord=1)<2e-17:
            break
    else:
        raise ArithmeticError("Taylor exponential failed to converge")
    return result


def pulse_response(rho,u,a,b,eps):
    def read(kick):
        post = u @ evolution(1j*kick*b)
        return np.trace(a @ post @ rho @ post.conj().T).real
    return (8*(read(eps)-read(-eps))-(read(2*eps)-read(-2*eps)))/(12*eps)


def measure(energies,vec,ops,rho,times,pairs,eps):
    h,i,f = ops
    occ = (vec.conj().T @ rho @ vec).diagonal().real
    np.testing.assert_allclose(rho@h,h@rho,atol=2e-14)
    ia,fa = [vec.conj().T @ op @ vec for op in (i,f)]
    data = {"occupation":occ.tolist(),"lines":{},"time_data":[]}
    all_pairs = [(m,n) for m in range(4) for n in range(m+1,4)]
    waves = []
    for m,n in all_pairs:
        gap = energies[n]-energies[m]
        amp = ia[m,n]*fa[n,m]
        assert abs(amp.real)<1e-12
        y = amp.imag
        sym = (occ[m]+occ[n])*y
        chi = -2*(occ[m]-occ[n])*y
        waves.append((gap,sym,chi))
        if [m,n] in pairs:
            data["lines"][f"{m}-{n}"] = {
                "gap":float(gap),"signed_Im_If_product":float(y),
                "positive_Im_IF_residue":float(occ[m]*y),
                "negative_Im_FI_residue":float(occ[n]*y),
                "reverse_over_forward":float(occ[n]/occ[m]),
                "inferred_beta":float(np.log(occ[m]/occ[n])/gap),
                "sym_IF_sine_coefficient":float(sym),"chi_IF_cosine_coefficient":float(chi)}
    for t in times:
        u = evolution(-1j*h*t)
        it = u.conj().T @ i @ u
        sym = np.trace(rho @ (it@f+f@it)/2).real
        chi_if = pulse_response(rho,u,i,f,eps)
        chi_fi = pulse_response(rho,u,f,i,eps)
        expected_sym = sum(b*np.sin(gap*t) for gap,b,c in waves)
        expected_chi = sum(c*np.cos(gap*t) for gap,b,c in waves)
        np.testing.assert_allclose([sym,chi_if,chi_fi],
                                   [expected_sym,expected_chi,-expected_chi],atol=3e-12)
        data["time_data"].append({"t":t,"sym_IF":float(sym),"force_kick_read_current":float(chi_if),
                                   "flux_kick_read_force":float(chi_fi)})
    return data


def calculate():
    cfg=json.loads((HERE/"independent_inputs.json").read_bytes())
    hop=np.zeros((4,4,4))
    for j in range(4):
        hop[j,(j+1)%4,j]=1
    t=np.array(cfg["hopping"])
    link=np.einsum("a,aij->ij",t,hop)
    h=np.diag(cfg["onsite"])-link-link.T
    current=1j*(link-link.T)/4
    dlink=hop[cfg["force_bond"]]
    force=cfg["hopping_derivative"]*(dlink+dlink.T)
    beta=cfg["beta"]
    e,v=np.linalg.eigh(h)
    boltzmann=evolution(-beta*h)
    rho=boltzmann/np.trace(boltzmann)
    populations=np.diag(v.conj().T@rho@v).real.copy()
    populations[2:]=populations[2:].mean()
    alt=v@np.diag(populations)@v.conj().T
    args=cfg["times"],cfg["lines"],cfg["kick_area"]
    thermal=measure(e,v,(h,current,force),rho,*args)
    other=measure(e,v,(h,current,force),alt,*args)
    for name in ("positive_Im_IF_residue","negative_Im_FI_residue"):
        np.testing.assert_allclose(thermal["lines"]["0-1"][name],other["lines"]["0-1"][name])
    assert abs(other["lines"]["2-3"]["chi_IF_cosine_coefficient"]) < 2e-15
    assert abs(other["lines"]["2-3"]["sym_IF_sine_coefficient"]) > 1e-4
    return {"eigenvalues":e.tolist(),"gibbs":thermal,"matched_nonthermal":other}


def compare(got,saved):
    if isinstance(got,dict):
        assert got.keys()==saved.keys()
        for name in got:
            compare(got[name],saved[name])
    elif isinstance(got,list):
        assert len(got)==len(saved)
        for a,b in zip(got,saved):
            compare(a,b)
    else:
        np.testing.assert_allclose(got,saved,atol=3e-12,rtol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    results=calculate()
    out=HERE/"independent_results.json"
    if checking:
        compare(results,json.loads(out.read_bytes()))
        print("3287 independent: pulse response, reciprocal sign, KMS lines and matched nonthermal control verified")
    else:
        out.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
