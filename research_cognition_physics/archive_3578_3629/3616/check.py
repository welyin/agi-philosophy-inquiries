import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    H=np.array([[1,1],[1,-1]])/np.sqrt(2)
    output=[]
    for overlap in cfg["which_path_overlaps"]:
        flags=np.array([[1,0],[overlap,np.sqrt(1-overlap**2)]])
        def propagate(n,m):
            a=np.array([1,1j])/np.sqrt(2)*np.array([1,(-1)**n])
            psi=H@(flags*a[:,None])
            psi[1]*=(-1)**m
            return psi.ravel()
        labels=[(n,m) for n in range(3) for m in range(3)]
        env=np.array([propagate(n,m) for n,m in labels])
        G=env@env.conj().T
        def coeff(n,m,i=0,j=0):return G[labels.index((n,m)),labels.index((i,j))]
        data=[coeff(1,0),coeff(0,1),coeff(2,0),coeff(0,2),coeff(1,1)]
        np.testing.assert_allclose(data,[0,0,1,1,-1j*overlap],atol=1e-14)
        # Reconstruct D_b(a,a') with a discrete Fourier inversion of measured coherences.
        D=np.zeros((2,2,2),complex)
        for b in range(2):
            for a in range(2):
                for ap in range(2):
                    D[b,a,ap]=sum((-1)**(a*n+ap*k+b*m)*coeff(n,m,k,0)
                                   for n in range(2) for k in range(2) for m in range(2))/8.
        np.testing.assert_allclose(D.diagonal(axis1=1,axis2=2),.25)
        assert abs(D[0,0,1])<=.25+1e-12
        W=cfg["tolerance"]
        output.append(dict(flag_overlap=overlap,one_clock_firsts=[data[0].real,data[1].real],
                           single_second=[data[2].real,data[3].real],joint_imag=data[4].imag,
                           equal_binary_joint_law_discrepancy_max=float(np.max(abs(G-np.array(
                               [[sum((-1)**((n-i)*a+(m-j)*b) for a in range(2) for b in range(2))/4
                                 for i,j in labels] for n,m in labels])))),
                           off_diagonal_history_magnitude=abs(D[0,0,1]),
                           witness_margin_with_common_error=abs(data[4].imag)-W-np.sqrt(2*W)))
    return dict(cases=output,critical_uniform_moment_error=2-np.sqrt(3))


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
