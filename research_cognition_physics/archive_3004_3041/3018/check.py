"""Few-body spectral poles, absolute molecular fractions and a source-force holdout."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class PoleEquation:
    def __init__(self, n, extent):
        # Gauss--Legendre quadrature in the log of the spectator momentum.
        x, weight = np.polynomial.legendre.leggauss(n)
        q2 = np.exp(2 * extent * x)
        self.q2 = q2
        self.measure = weight * extent * q2
        self.qsum = np.add.outer(q2, q2)
        self.qproduct = np.multiply.outer(q2, q2)

    def kernel(self, b, width):
        subenergy = b + 0.75*self.q2
        denominator = np.log(subenergy) + width*(subenergy-1)
        weights = np.sqrt(self.measure / denominator)
        s = b+self.qsum
        angular = s*s-self.qproduct
        return 4*np.multiply.outer(weights,weights)/np.sqrt(angular), denominator, angular

    def pole(self, width, level):
        lo, hi = (1.000001, 22.) if level==0 else (1.000001, 2.)
        def eigenvalue(b):
            return np.linalg.eigvalsh(self.kernel(b,width)[0])[-1-level]
        assert eigenvalue(lo)>1>eigenvalue(hi)
        for _ in range(36):
            mid = (lo+hi)/2
            if eigenvalue(mid)>1:
                lo=mid
            else:
                hi=mid
        b=(lo+hi)/2
        k, denominator, angular=self.kernel(b,width)
        vals, vec=np.linalg.eigh(k)
        v=vec[:,-1-level]
        x=b+.75*self.q2
        db=-.5*np.add.outer((1/x+width)/denominator,(1/x+width)/denominator)-(b+self.qsum)/angular
        dw=-.5*np.add.outer((x-1)/denominator,(x-1)/denominator)
        slope=-(v @ (k*dw) @ v)/(v @ (k*db) @ v)
        assert abs(vals[-1-level]-1)<1e-8
        return float(b),float(slope)


def bind_after_detuning(width, u):
    # Positive binding after a molecular energy shift u (energies in original B2).
    lo,hi=.0001,2.
    for _ in range(65):
        mid=(lo+hi)/2
        if (1-mid)-np.log(mid)/width > u:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def observables(c):
    result={}
    meshes=c["log_meshes"]
    for n,extent in meshes:
        solver=PoleEquation(n,extent)
        rows={}
        for w in [0.,*c["widths_at_reference"]]:
            poles=[solver.pole(w,j) for j in range(2)]
            b=np.array([row[0] for row in poles])
            if w==0:
                np.testing.assert_allclose(b,c["reference_zero_range_ratios"],rtol=1.5e-5)
                rows["broad"]=b.tolist()
                continue
            z2=w/(1+w)
            z3=z2*(b+w*np.array([row[1] for row in poles]))
            assert np.all((z3>0) & (z3<1))
            shifted=bind_after_detuning(w,c["other_detuning"])
            bound_at_second=shifted*np.array([solver.pole(w*shifted,j)[0] for j in range(2)])
            if n==meshes[-1][0]:
                du=1e-4
                offsets=[]
                for det in (-du,du):
                    B=bind_after_detuning(w,det)
                    offsets.append(-B*np.array([solver.pole(w*B,j)[0] for j in range(2)]))
                np.testing.assert_allclose((offsets[1]-offsets[0])/(2*du),z3,atol=3e-6)
            force=-z3*c["source_derivative"]
            rows[str(w)]={"binding_ratios":b.tolist(),"dimer_molecular_probability":z2,
                          "trimer_molecular_probabilities":z3.tolist(),"line_gap":float(b[0]-b[1]),
                          "state_forces":force.tolist(),"force_excited_minus_ground":float(force[1]-force[0]),
                          "shifted_B2":shifted,"second_port_binding":bound_at_second.tolist(),
                          "second_port_spectroscopic_gap":float(bound_at_second[0]-bound_at_second[1])}
        result[str(n)]=rows
    pair=[result[str(meshes[-1][0])][str(w)] for w in c["widths_at_reference"]]
    # The two differential forces overlap at the registered resolution. A ground-state
    # force against the same free-atom baseline has adequate contrast.
    assert abs(pair[0]["force_excited_minus_ground"]-pair[1]["force_excited_minus_ground"])<2*c["independent_force_halfwidth"]
    assert abs(pair[0]["state_forces"][0]-pair[1]["state_forces"][0])>2*c["independent_force_halfwidth"]
    assert pair[0]["binding_ratios"][1]-1>2*c["measured_gap_halfwidth"]>pair[1]["binding_ratios"][1]-1
    for w in c["widths_at_reference"]:
        for field in ("binding_ratios","trimer_molecular_probabilities","second_port_binding"):
            np.testing.assert_allclose(result[str(meshes[0][0])][str(w)][field],
                                       result[str(meshes[-1][0])][str(w)][field],atol=6e-6)
    return result


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=4e-8,rtol=3e-8)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=observables(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        with path.open("x",encoding="utf8") as target:
            target.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    else:
        check(out,json.loads(path.read_bytes()))
        print("3018: dimer, two trimer poles, molecular source and second port verified")
