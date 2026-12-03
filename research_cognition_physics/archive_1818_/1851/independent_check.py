"""Test one partial-record repair on a closed triangle of the six-station ring."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent
LINEAGE=ARCHIVE.parent.parent/"猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
I=np.eye(2)
PAULI=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-12)


def participators():
    sys.path.insert(0,str(LINEAGE))
    try:
        probe=runpy.run_path(str(LINEAGE/"public_choice_quantum_return.py"))
        successor=runpy.run_path(str(LINEAGE/"living_ledger_succession.py"))
    finally:
        sys.path.pop(0)
    return probe,successor["handover_columns"](2)


def phase_read(probe,old,a,b):
    state=np.zeros((2,2,2,2)+a.shape,complex)
    state[old,0,0,0]=a/math.sqrt(2)
    state[old,1,0,0]=b/math.sqrt(2)
    out=probe["issue_reading"](state,0.,0,(2,3))
    same(np.linalg.norm(out[:,:,0,1])+np.linalg.norm(out[:,:,1,0]),0.)
    return (np.linalg.norm(out[:,:,0,0])**2-np.linalg.norm(out[:,:,1,1])**2)


def inspect(sign,probe,handover,low,high):
    axes=PAULI.copy()
    axes[2]*=sign
    r=.8
    major,minor=math.sqrt((1+r)/2),math.sqrt((1-r)/2)
    forms=[((major+minor)*I+(major-minor)*axis)/2 for axis in axes]
    densities=[(I+r*p)/2 for p in axes]
    for a,rho in zip(forms,densities):
        same(a@a.conj().T,rho)
    units=[];fid=[];small=[]
    for i,j in ((0,1),(1,2),(2,0)):
        product=forms[i].conj().T@forms[j]
        left,s,right=np.linalg.svd(product)
        optimum=right.conj().T@left.conj().T
        same(np.trace(product@optimum),s.sum())
        units.append(optimum);fid.append(s.sum());small.append(s.min())
    same(fid,math.sqrt(17)/5*np.ones(3))
    fixes=[I,units[0],units[1]@units[0]]
    # Measured site-local unitaries on S implement right multiplication on the purification.
    after=[a@handover.T@v for a,v in zip(forms,fixes)]
    for z,rho in zip(after,densities):
        same(z@z.conj().T,rho)
    edges=[]
    for i,j in ((0,1),(1,2),(2,0)):
        real,imag=[phase_read(probe,choice,after[i],after[j]) for choice in (0,1)]
        same(real+1j*imag,np.vdot(after[i],after[j]))
        edges.append(complex(real,imag))
    same(edges[:2],fid[:2])
    same(edges[2],(65+sign*16j)/85)
    loop=units[2]@units[1]@units[0]
    theta=math.acos(np.clip(abs(np.trace(loop))/2,0.,1.))
    projective_norm_sq=4-2*abs(np.trace(loop))
    bound=min(small)*projective_norm_sq/18
    heat=lambda v: low+(high-low)*(1-v)/2
    first_two_abs_tol=1e-5
    predict_error=2*fid[0]*math.sqrt(2*first_two_abs_tol/min(small))
    return {
        "individually_optimal_real_visibility":round(fid[0],10),
        "first_two_complex_readings":[[round(e.real,10),round(e.imag,10)] for e in edges[:2]],
        "third_complex_reading":[round(edges[2].real,10),round(edges[2].imag,10)],
        "third_absolute_visibility_after_two_seam_calibration":round(abs(edges[2]),10),
        "last_seam_X_Y_bath_heat_over_gap":[round(heat(v),10) for v in (edges[2].real,edges[2].imag)],
        "projective_return_eigenangle_radians":round(theta,10),
        "at_least_one_visibility_loss_any_single_correction_lower_bound":round(bound,10),
        "first_two_real_visibility_deficit_per_edge_for_error_example":first_two_abs_tol,
        "third_complex_readout_error_enclosure_about_ideal":round(predict_error,10)
    }


def main():
    probe,ready_transfer=participators()
    bath=json.loads((ARCHIVE/"1847/independent_results.json").read_bytes())["angles_by_transition_probability"]
    low=bath["shared_1.0"]["bath_heat_over_gap"]
    high=2*bath["fresh_1.0"]["bath_heat_over_gap"]-low
    same([low,high],[-.2,.5])
    results={name:inspect(sign,probe,ready_transfer,low,high)
             for name,sign in (("right_handed",1),("left_handed",-1))}
    # A classical inaccessible which-site copy makes every pair of distinct residues orthogonal.
    a=np.kron(np.eye(3)[:,0],np.array([.8,.6]))
    b=np.kron(np.eye(3)[:,1],np.array([.6,.8]))
    same([phase_read(probe,i,a,b) for i in (0,1)],0.)
    old_source=json.loads((ARCHIVE/"1849/results.json").read_bytes())
    source_rate=(4/729)**2*old_source["light"]["identical_pure"][6]
    same(source_rate,(4/729)**2*5/16)
    return {"source_units":"k=6; stations 0,1,2,0 use +pi/3,+pi/3,-2pi/3; thermal gap from 1847",
            "k6_per_original_six_sources_before_additional_herald_and_read_losses":round(source_rate,14),
            "conditional_on_successful_prepared_source":True,"mirror_runs":results,
            "heat_each_quadrature_with_an_additional_unread_perfect_site_copy":round((low+high)/2,10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=main()
    out=HERE/"independent_results.json"
    if args.check:
        if json.loads(out.read_bytes())!=data:
            raise SystemExit("Three-seam repair receipt differs.")
    else:
        out.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("1851 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
