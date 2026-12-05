"""Test the six-source decoder and the finite CAR source change without fitting d."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def lower(mode,n):
    matrix=np.zeros((2**n,2**n),complex)
    for occupied in range(2**n):
        if occupied & (1<<mode):
            parity=(occupied & ((1<<mode)-1)).bit_count()%2
            matrix[occupied^(1<<mode),occupied]=(-1)**parity
    return matrix


def run():
    cfg=load(HERE/"inputs.json")
    pvals=[row["flag"] for row in load(HERE/cfg["old_cargo"])["cases"]]
    signs=np.array([r[2] for r in cfg["source_sampling"]])
    dp=cfg["population_error"]
    gap=cfg["normalized_work_gap"]
    levels=cfg["apparatus_levels"]
    W=cfg["work_initial_level"]
    assert levels==3 and W==1 and signs.sum()==0
    flip=np.eye(2*levels)
    for k in range(1,levels):
        i,j=k,levels+k-1
        flip[[i,j]]=flip[[j,i]]
    energy_dw=np.diag(gap*np.array([b+w for b in range(2) for w in range(levels)]))
    assert np.allclose(flip@energy_dw,energy_dw@flip)
    rates=[]
    for p in pvals:
        err=0.
        for bits in product(range(2),repeat=6):
            physical=0.
            for n,sgn in zip(bits,signs):
                trigger=n if sgn==1 else 1-n
                uu=flip if trigger else np.eye(2*levels)
                for b,pr in enumerate([1-p,p]):
                    idx=int(np.argmax(uu[:,levels*b+W]))
                    dest,work=divmod(idx,levels)
                    assert dest+work==b+W
                    physical += pr*dest/6
            err=max(err,abs(physical-(.5+(1-2*p)*np.dot(signs,bits)/6)))
        assert err<5e-16
        rlo=1-2*(p+dp); rhi=1-2*(p-dp)
        separation=(7*rlo-rhi)/48
        rates.append(dict(population=p,cycle_gain=(1-2*p)/6,algebra_max_error=err,
                          curved_branch_gap_per_d=separation,
                          single_branch_total_error_per_d=separation/4,
                          pair_separation_after_errors_per_d=separation/2))
    # Toy matrix tests only the new all-state CAR identity. Its entries do
    # not calibrate any mass, local energy spread or phase of the 1305 run.
    h=np.array([[1,.3+.4j,.12j],[.3-.4j,-.7,.2],[ -.12j,.2,.9]],complex)
    f=np.array([1,0,0]); q=np.outer(f,f); I=np.eye(3)
    g=(I-q)@h@f
    aa=[lower(i,3) for i in range(3)]
    def dGamma(t):
        return sum(t[i,j]*(aa[i].conj().T@aa[j]) for i in range(3) for j in range(3))
    H,N=dGamma(h),dGamma(q)
    off=np.eye(len(N))-N
    op=N@H@N+off@H@off-H
    predicted=-dGamma(np.outer(g,f.conj())+np.outer(f,g.conj()))
    assert np.max(abs(op-predicted))<1e-14
    width=float(np.linalg.norm(g))
    eig=np.linalg.eigvalsh(op)
    assert abs(eig[-1]-width)<2e-14 and abs(eig[0]+width)<2e-14
    bad=(pvals[0]-pvals[1])/2
    assert bad>.013
    return dict(work_gap=gap,rows=rates,conditional_gain_ratio=(1-2*pvals[1])/(1-2*pvals[0]),
                menu_dependent_p_false_signal=bad,toy_CAR_width=width,
                toy_spectrum=eig.tolist(),actual_finite_window_d=None)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    flags=parser.parse_args()
    analysis=run(); result=HERE/"results.json"
    if flags.write:
        result.write_text(json.dumps(analysis,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if flags.check:
        stored=load(result)
        for a,b in zip(stored["rows"],analysis["rows"]):
            for key in a: np.testing.assert_allclose(a[key],b[key],atol=5e-16)
        for key in analysis.keys()-{"rows","actual_finite_window_d"}:
            np.testing.assert_allclose(stored[key],analysis[key],atol=5e-15)
        assert stored["actual_finite_window_d"] is None
    print("2810 PASS",analysis["conditional_gain_ratio"],analysis["toy_CAR_width"])
