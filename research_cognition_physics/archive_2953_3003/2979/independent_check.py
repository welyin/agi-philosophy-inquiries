"""Independent moment inequalities, hidden Dirac thresholds and a direct 4D Maxwell-symbol check."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def flat(q, mass, alpha, nodes, weights):
    y = nodes*(1-nodes)
    return 2*alpha*float(weights @ (y*np.log1p(q*y/mass**2)))/(math.pi*q)


def coefficient_bounds(pu, pv, u, v, mmin):
    first = (pu-pv)/(v-u)
    norm = (v*pv-u*pu)/(v-u)
    assert norm>0 and first>0
    linear = norm+(u+v)*first
    return [linear+u*v*first**2/norm, linear+u*v*first*4/(27*mmin**2)]


def tensor_audit():
    metric = np.diag([-1.,1,1,1])
    null_covector = np.array([.5,0,0,.5])
    transverse = np.eye(4)[1:3]
    wedges = [np.outer(null_covector,e)-np.outer(e,null_covector) for e in transverse]
    w, c = .07, .003
    curvature = w*(np.einsum("ab,cd->abcd",wedges[0],wedges[0])
                   -np.einsum("ab,cd->abcd",wedges[1],wedges[1]))
    assert np.linalg.norm(np.einsum("ac,abcd->bd",metric,curvature))<1e-15
    assert np.max(abs(curvature+curvature.transpose(0,2,3,1)+curvature.transpose(0,3,1,2)))<1e-15
    def action(n, pol):
        k = np.array([1.,0,0,n])
        strength = np.outer(k,pol)-np.outer(pol,k)
        maxwell = -.25*np.sum(strength*(metric@strength@metric))
        return maxwell+c*np.einsum("abcd,ab,cd",curvature,strength,strength)
    ratios = []
    for j,e in enumerate(transverse):
        zero = action(0,e)
        linear = (action(1,e)-action(-1,e))/2
        quadratic = (action(1,e)+action(-1,e))/2-zero
        n = max(np.roots([quadratic,linear,zero]))
        sigma = 1-2*j
        exact = (1+2*c*w*sigma)/(1-2*c*w*sigma)
        assert abs(exact-n)<2e-15
        ratios.append(float(n))
    return dict(amplified_tensor_check_indices=ratios,
                finite_tensor_first_order_pair_over_cw=(ratios[0]-ratios[1])/(c*w))


def compute(cfg):
    inp=cfg["flat_calibration"]
    u,v=inp["u_M2"]
    pu,pv=inp["reduced_screening_over_u_Mminus2"]
    eu,ev=inp["absolute_measurement_bound_Mminus2"]
    mmin=math.sqrt(inp["minimum_pair_threshold_M2"])/2
    cases=[coefficient_bounds(pu+i*eu,pv+j*ev,u,v,mmin)
           for i,j in itertools.product([-1,1],repeat=2)]
    envelope=[min(p[0] for p in cases),max(p[1] for p in cases)]
    nodes, weights=np.polynomial.legendre.leggauss(160)
    x=(nodes+1)/2
    weights=weights/2
    fixture=cfg["holdout_fixture"]
    al=fixture["alpha_unit"]
    spec=list(zip(fixture["masses_M"],fixture["charges_in_e"]))
    p0=sum(al*z*z/(15*math.pi*m*m) for m,z in spec)
    predictions=[sum(z*z*flat(t,m,al,x,weights) for m,z in spec) for t in (u,v)]
    assert envelope[0]<=p0<=envelope[1]
    assert abs(predictions[0]-pu)<=eu and abs(predictions[1]-pv)<=ev
    # Exact matching is obtained by inverting the positive 2-by-2 heavy-mass response.
    # Listed numerical entries illustrate the analytic family as the added mass tends to zero.
    masses=(1.,2.4)
    matrix=np.array([[flat(t,m,al,x,weights) for m in masses] for t in (u,v)])
    base=np.linalg.solve(matrix,[pu,pv])
    assert min(base)>0
    rows={}
    for ml in [1e-5,1e-7,1e-9]:
        signal=ml*np.array([flat(t,ml,al,x,weights) for t in (u,v)])
        heavy=np.linalg.solve(matrix,np.array([pu,pv])-signal)
        assert min(heavy)>0 and max(abs(matrix@heavy+signal-[pu,pv]))<1e-18
        p0_alt=al/(15*math.pi)*(1/ml+sum(w/m**2 for m,w in zip(masses,heavy)))
        rows[str(ml)]={"adjusted_heavy_charges_squared":heavy.tolist(),"P0":float(p0_alt)}
    geo=cfg["geometric_readout"]
    w,minus_w=geo["orthogonal_curvature_projections_M2"]
    assert abs(w+minus_w)<1e-15
    omega,L=geo["omega_M"],geo["path_length_per_M"]
    scale=omega*L*w
    ephase=scale*geo["conditional_combined_theory_and_background_error_in_delta_n_over_w_Mminus2"]+geo["conditional_phase_readout_error_rad"]
    phase_box=[-scale*envelope[1]/3-ephase,-scale*envelope[0]/3+ephase]
    ct=geo["alternative_added_CFF_coefficient_Mminus2"]
    alt=[x+8*ct*scale for x in phase_box]
    assert phase_box[1]<alt[0]
    return dict(P0_envelope_Dirac=envelope,c_envelope=[-envelope[1]/24,-envelope[0]/24],
                P0_fixture=p0,flat_fixture=predictions,one_loop_c=-p0/24,phase_estimate=-p0*scale/3,
                phase_minimal=phase_box,phase_alternative=alt,
                unbounded_without_gap_with_variable_charges=rows,**tensor_audit())


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items(): compare(v,b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_bytes()))
        print("2979 two-window Dirac bounds, hidden thresholds and literal Maxwell-Riemann 4D symbol OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

