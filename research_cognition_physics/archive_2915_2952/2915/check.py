"""Infer an affine vertex response from three flat proper-delay recoil channels."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def moments(mu, var, last):
    values = [1.,mu]
    for k in range(2,last+1):
        values.append(mu*values[-1]+(k-1)*var*values[-2])
    return values


def averaged_sinc(mu, var, t):
    m = moments(mu,var,10)
    return sum(2*(-1)**j*t**(2*j)*m[2*j]/math.factorial(2*j+2) for j in range(5))


def gate_rows(cfg, slopes):
    tag = cfg["integer_tag"]
    profile = read(cfg["source_pair_modes"])
    pair, = [r for r in profile["rows"] if [r[x] for x in ("n","j","z")]==tag]
    branch = cfg["source_branch"]
    archive = read(cfg["source_gate"])["models"][branch]
    d = pair["signed_mismatch_GeV"]/cfg["higgs_mass_GeV"]
    strength = pair["expected_mode_number"]*pair[branch]["conditional_first_order"]
    strength /= 64*pair["rectangular_window_sinc_squared"]
    means=np.array(cfg["momentum_means"])
    spread=cfg["momentum_std"]
    inertia=cfg["inertia_each"]
    k=cfg["score_wave_number"]
    mu=d+(slopes@means+slopes@slopes/2)/inertia
    var=(spread/inertia)**2*(slopes@slopes)
    rows=[]
    for t in cfg["readout_times"]:
        shape=averaged_sinc(mu,var,t)
        remainder=2*t**10*moments(mu,var,10)[10]/math.factorial(12)
        scores=[]
        for slope in slopes:
            shifted=averaged_sinc(mu+1j*k*slope*spread**2/inertia,var,t)
            numerator=cmath.exp(1j*k*slope-(k*spread)**2/2)*shifted
            scores.append(numerator.imag/shape)
        p=strength*t*t*shape
        fixed=strength*t*t*np.sinc(d*t/(2*math.pi))**2
        amp_error=archive["cubic_amplitude_remainder"]*(t/8)**3
        norm_lower=math.sqrt(p)*(1-1e-10)-amp_error
        trace=2*amp_error/norm_lower
        assert remainder<1.e-24 and p>0 and trace<1.e-15
        rows.append(dict(time=t, selected_tag_first_order=p, first_order_relative_to_fixed=p/fixed-1,
                         lower_tag=norm_lower**2, conditional_sine_scores=scores,
                         conditional_half_trace_bound=trace, gaussian_shape_remainder=remainder))
    return rows


def run():
    cfg=read("inputs.json")
    nominal=np.array(cfg["synthetic_material_slopes"])
    pos=np.array(cfg["vertices"])
    d=np.array([pos[j]-pos[i] for i,j in cfg["edges"]])
    length=np.linalg.norm(d,axis=1)
    normal=d/length[:,None]
    T=np.diag([1.,-1.])
    S=np.array([[0.,1.],[1.,0.]])
    H=(T+S)/math.sqrt(2)
    directions={"normal":T,"off_diagonal":S,"held_rotated":H,"uniform":np.eye(2)}
    def geometry(G):
        return length*np.einsum("ij,jk,ik->i",normal,G,normal)

    rows=gate_rows(cfg,nominal)
    single=gate_rows(cfg,np.array([1.,0.,0.]))
    fixed=gate_rows(cfg,np.zeros(3))
    flip=nominal*np.array([1,1,-1])
    hidden=gate_rows(cfg,flip)
    for r,s in zip(rows,hidden):
        assert r["selected_tag_first_order"]==s["selected_tag_first_order"]
        assert r["conditional_sine_scores"][:2]==s["conditional_sine_scores"][:2]
    assert abs(single[-1]["conditional_sine_scores"][0]-0.02425476)<2.e-8
    # Inversion sees the three conditional receipts alone and uses independent Gaussian calibration.
    k=cfg["score_wave_number"]
    spread=cfg["momentum_std"]
    visibility=math.exp(-(k*spread)**2/2)
    fitted=np.arcsin(np.array(rows[0]["conditional_sine_scores"])/visibility)/k
    K=cfg["slope_prior_absolute_upper"]
    t=rows[0]["time"]
    sig_max=math.sqrt(3)*K*spread/cfg["inertia_each"]
    weight_drift=2*(t/3)*sig_max/.999
    score_stat=cfg["tag_score_statistical_half_width"]
    # The common certified 0.999 lower for this time also holds throughout the compact slope box.
    d0=read(cfg["source_pair_modes"])
    pair,=[u for u in d0["rows"] if [u[x] for x in ("n","j","z")]==cfg["integer_tag"]]
    max_detuning=abs(pair["signed_mismatch_GeV"]/cfg["higgs_mass_GeV"])
    max_detuning+=(K*sum(np.abs(cfg["momentum_means"]))+1.5*K*K)/cfg["inertia_each"]
    assert 1-t*t*(max_detuning**2+sig_max**2)/12>.999
    fit_error=(score_stat+1.e-8+weight_drift+2.e-15)/(k*visibility*math.cos(k*K))
    assert fit_error<cfg["inferred_slope_error"] and np.max(abs(fitted-nominal))<fit_error
    b={}
    for name,G in directions.items():
        coeff=geometry(G)
        error=cfg["inferred_slope_error"]*sum(abs(coeff))
        error+=2*cfg["edge_vector_error"]*sum(abs(fitted)+cfg["inferred_slope_error"])
        b[name]=dict(edge_sensitivities=coeff.tolist(), predicted_b=float(fitted@coeff),
                     ideal_b=float(nominal@coeff), absolute_calibration_bound=float(error),
                     hidden_BC_sign_flip_b=float(flip@coeff))
    assert np.linalg.matrix_rank([geometry(G) for G in (np.eye(2),T,S)])==3
    assert np.linalg.matrix_rank([geometry(T),geometry(S)])==2
    node_impulses=np.zeros((3,2))
    for (i,j),n,s in zip(cfg["edges"],normal,nominal):
        node_impulses[i]-=s*n
        node_impulses[j]+=s*n
    assert np.max(abs(node_impulses.sum(axis=0)))<1.e-14
    tensor=pos.T@node_impulses
    assert np.allclose(tensor,tensor.T)
    # Unit determinant exponential F, using H^2=1.
    endpoint={}
    for u in (-cfg["finite_holdout_strain"],cfg["finite_holdout_strain"]):
        deformation=math.cosh(u)*np.eye(2)+math.sinh(u)*H
        delta=np.linalg.norm(d@deformation.T,axis=1)-length
        # For f(d)=|Fd|-|d|, integral over the strain path bounds its gradient.
        # d/du |e^(uH)d| is the previous response, differentiated at the deformed edge.
        geom_error=2*math.expm1(abs(u))*cfg["edge_vector_error"]
        bound=cfg["inferred_slope_error"]*sum(abs(delta))+geom_error*sum(abs(fitted)+cfg["inferred_slope_error"])
        endpoint[str(u)]=dict(phase_rad=float(fitted@delta), ideal_rad=float(nominal@delta),
                              synthetic_corrected_readout_sine=float(math.sin(nominal@delta)),
                              absolute_calibration_bound=float(bound))
    n_tag=math.ceil(2*math.log(6/cfg["score_failure_all_three"])/score_stat**2)
    launch=math.ceil(2*n_tag/rows[0]["lower_tag"])
    return dict(flat_calibration_constraint="three separately resolved mechanical scores; same event tag",
                fitted_slopes=fitted.tolist(), slope_error_upper=fit_error,
                tensor=tensor.tolist(), per_pair_constraint_node_impulses=node_impulses.tolist(),
                response_by_direction=b, held_finite_strain=endpoint,
                finite_gate_multi=rows, finite_gate_only_AB=single, finite_gate_uncoupled=fixed,
                initial_total_mechanical_energy=(3*spread**2+sum(x*x for x in cfg["momentum_means"]))/(2*cfg["inertia_each"]),
                sufficient_true_tags=n_tag, sufficient_independent_launches_ideal_efficiency=launch)


def same(a,b,field=""):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k],k) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y,field) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    if isinstance(a,int):
        return math.isclose(a,b,rel_tol=1.e-14)
    absolute=5.e-16 if field=="first_order_relative_to_fixed" else 1.e-47
    return math.isclose(a,b,rel_tol=2.e-10,abs_tol=absolute)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as stream:
            stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if args.check or not args.write:
        assert same(result,read("results.json"))
    print("Held-out rotated b:",result["response_by_direction"]["held_rotated"])
