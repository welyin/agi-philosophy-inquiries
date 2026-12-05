"""Check the actual primal travel-time menu of two switchable equal-area media."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import numpy as np

HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE/"inputs.json").read_bytes())


def qform(g, v):
    return sum(v[i]*g[i][j]*v[j] for i in range(2) for j in range(2))


def four_reads(s):
    first = [[1/s,0],[0,s]]
    other = [[s,0],[0,1/s]]
    c=s+1/s
    axis2=1/s
    diag2=4/c
    for sign in (1,-1):
        # Two prescribed segments, whose endpoint time equals the dual speed lower bound.
        v1=(s/c,sign/(s*c))
        v2=(1/(s*c),sign*s/c)
        assert (v1[0]+v2[0],v1[1]+v2[1])==(1,sign)
        assert qform(first,v1)==qform(other,v2)==1/c
        assert qform(other,(1,sign))==qform(first,(1,sign))==c
    ratio=(2*diag2)/(4*axis2)
    assert ratio==2*s*s/(1+s*s)
    assert ratio/(2-ratio)==s*s
    return axis2,diag2,ratio


def check_relay():
    old=runpy.run_path(str(HERE/SPEC["old_routing"]))
    swap=old["SWAP"]
    number=old["E"]
    energy=np.kron(number,np.eye(2))+np.kron(np.eye(2),number)
    assert np.array_equal(swap@energy,energy@swap)
    bell=np.eye(2).ravel()/np.sqrt(2)
    psi=np.kron(np.kron(np.eye(2)[0],bell),np.eye(2)[0])
    # The relay swaps the unknown half of the Bell pair and its adjacent receiving port.
    src=psi.reshape(2,2,2,2)
    y=np.kron(np.eye(4),swap)
    out=(y@psi).reshape(2,2,2,2)
    np.testing.assert_allclose(out,src.swapaxes(2,3))
    np.testing.assert_allclose(y@out.ravel(),psi)
    return True


def run():
    s=F(2)
    table=SPEC["two_side_fixture"]
    first,second=[[[F(v) for v in row] for row in table[key]] for key in ("A","B")]
    assert first[0][0]*first[1][1]==second[0][0]*second[1][1]==1
    rows=[four_reads(F(j,10)) for j in range(10,51)]
    axis2,diag2,j=four_reads(s)
    assert j==F(8,5) and diag2==F(8,5) and axis2==F(1,2)
    direct2=qform(first,(1,1))
    assert qform(second,(1,1))==direct2
    tau=F(SPEC["switch_delay"])
    cases=[]
    for sc in SPEC["example_scales"]:
        k=F(sc)
        # Direct time is k*sqrt(5/2); mixed time is k*sqrt(8/5) + tau.
        # Their difference without the toll is k/sqrt(10).
        wins=k*k>10*tau*tau
        cases.append({"distance_scale":sc,"winning_path":"switch" if wins else "direct",
                      "one_way_time":round(min(float(k)*math.sqrt(float(direct2)),
                                               float(k)*math.sqrt(float(diag2))+float(tau)),12)})
    assert [x["winning_path"] for x in cases]==["direct","switch"]
    g=np.array(first,dtype=float)
    h=np.array(second,dtype=float)
    max_residual=0.
    for angle in np.linspace(0.,2*np.pi,31,endpoint=False):
        frame=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])@np.array([[1.,.3],[.1,1.2]])
        ga,gb=frame.T@g@frame,frame.T@h@frame
        spec=np.linalg.eigvals(np.linalg.solve(ga,gb))
        max_residual=max(max_residual,abs(spec.max()-4),abs(spec.min()-.25))
    assert max_residual<1e-12
    return {"squared_axis_time":str(axis2),"squared_mixed_diagonal_time":str(diag2),
            "squared_best_direct_diagonal_time":str(direct2),"parallelogram_ratio":str(j),
            "largest_relative_metric_eigenvalue":str(j/(2-j)),
            "rational_axis_families_checked":len(rows),"generic_coordinate_changes":31,
            "finite_delay_cases":cases,"resonant_payload_relay_check":check_relay()}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=run()
    output=HERE/"results.json"
    if args.check:
        if results!=json.loads(output.read_bytes()):
            raise ValueError("Effective travel-time geometry changed")
    else:
        with output.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(results,indent=2)+"\n")
    print("1831 PASS",sha256(output.read_bytes()).hexdigest()[:12])
