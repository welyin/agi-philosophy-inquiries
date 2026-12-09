"""Compare three isotope shapes on the held-out APV data with a single reference."""
import argparse
import json
from math import erfc, exp, pi, sqrt
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def tail_three_dof(x):
    return erfc(sqrt(x/2)) + sqrt(2*x/pi)*exp(-x/2)


def test_shape(f, data, ref, hold, covariances):
    ratios=f/f[ref]
    contrast=np.eye(len(data))[hold]
    contrast[:,ref]=-ratios[hold]
    residual=contrast@data
    diagnostics={}
    for name,cov in covariances.items():
        rcov=contrast@cov@contrast.T
        chi=float(residual@np.linalg.solve(rcov,residual))
        # The residual test is equivalent to GLS after profiling a single common amplitude.
        fit=float(f@np.linalg.solve(cov,data)/(f@np.linalg.solve(cov,f)))
        e=data-fit*f
        assert np.isclose(e@np.linalg.solve(cov,e),chi,rtol=1e-11)
        diagnostics[name]={"residual_covariance":rcov.tolist(),
                          "marginal_widths":np.sqrt(np.diag(rcov)).tolist(),
                          "chi_square_3dof":chi,"gaussian_tail":tail_three_dof(chi)}
    return {"predicted_ratio_to_reference":ratios[hold].tolist(),
            "predicted_positive_magnitude":(ratios[hold]*data[ref]).tolist(),
            "measured_minus_prediction":residual.tolist(),
            "relative_gain_needed_to_hit_central_values":(data[hold]/(ratios[hold]*data[ref])-1).tolist(),
            "diagnostics":diagnostics}


def slope_interval(n,ref,data,cov,cut,z):
    # Exact profile for t=b/a within a fixed-covariance Gaussian linear model.
    design=np.column_stack([np.ones(len(n)),n-n[ref]])
    inv=np.linalg.inv(cov)
    v=np.linalg.inv(design.T@inv@design)
    a,b=v@design.T@inv@data
    roots=np.sort(np.roots([a*a-cut*v[0,0],-2*a*b+2*cut*v[0,1],b*b-cut*v[1,1]]))
    assert np.min(roots)>0
    return {"common_amplitude":a,"slope_per_neutron":b,"t_best":b/a,
            "t_interval":roots.tolist(),"q_p_over_q_n_interval":
                sorted(((1/roots-n[ref])/z).tolist())}


def compute(c):
    n=np.array(c["mass_numbers"])-c["atomic_number"]
    y=-np.array(c["signed_zeta_over_beta_mV_per_cm"])
    s=np.array(c["statistical_widths"])
    u=np.array(c["systematic_widths"])
    ref=c["mass_numbers"].index(c["reference_mass"])
    hold=[i for i in range(len(y)) if i!=ref]
    q=c["effective_qp"]*c["atomic_number"]+c["effective_qn"]*n
    vstat=np.diag(s*s)
    covs={"stat_only_or_common_gain_on_true_shape":vstat,
          "independent_reported_systematics":vstat+np.diag(u*u),
          "fully_correlated_additive_systematics":vstat+np.outer(u,u)}
    models={name:test_shape(f,y,ref,hold,covs)
            for name,f in {"weak_charge":-q,"neutrons_only":n,"constant":np.ones(4)}.items()}
    delta=y[-1]-y[0]
    bound=sqrt(s[0]**2+s[-1]**2+(u[0]+u[-1])**2)
    sm_end=q[-1]/q[0]
    n_end=n[-1]/n[0]
    split=sm_end-n_end
    frac=c["illustrative_endpoint_response_band_fraction"]
    def gain_needed(t):
        lo=y[-1]-t*s[-1]-u[-1]
        hi=y[0]+t*s[0]+u[0]
        return max(0.,(lo-hi)/(lo+hi))
    stats=models["weak_charge"]["diagnostics"]["independent_reported_systematics"]
    assert stats["chi_square_3dof"]<3 and models["constant"]["diagnostics"]["independent_reported_systematics"]["chi_square_3dof"]>40
    return {"tested_mass_numbers":[c["mass_numbers"][i] for i in hold],"signed_weak_charges":q.tolist(),
            "observed_positive_magnitudes":y.tolist(),"models":models,
            "calibrated_SM_minus_n_only_predictions":(y[ref]*(q/q[ref]-n/n[ref]))[hold].tolist(),
            "endpoints":{
                "observed_dimensionless_ratio":y[-1]/y[0],"observed_difference_mV_per_cm":delta,
                "difference_width_worst_systematic_correlation":bound,
                "difference_over_worst_width":delta/bound,
                "min_allowed_max_fractional_isotope_gain_for_constant_central":delta/(y[-1]+y[0]),
                "min_gain_for_flat_with_2stat_and_1syst_boxes":gain_needed(2),
                "min_gain_for_flat_with_3stat_and_1syst_boxes":gain_needed(3),
                "sm_ratio":sm_end,"neutron_only_ratio":n_end,
                "future_observable_halfwidth_ideal":split/2,
                "future_observable_halfwidth_with_independent_relative_model_band":
                    (split-frac*(sm_end+n_end))/2},
            "all_four_secondary_free_slope_diagnostic":
            slope_interval(n,ref,y,covs["independent_reported_systematics"],
                           c["shape_interval_chi2_1dof"],c["atomic_number"]),
            "proton_neutron_ratio_assumed":c["effective_qp"]/c["effective_qn"]}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    else:
        assert np.allclose(a,b,rtol=2e-11,atol=1e-14)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result=compute(cfg)
    target=HERE/"results.json"
    if ap.parse_args().write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        same(json.loads(target.read_text(encoding="utf-8")),result)
    print(json.dumps(result["endpoints"],indent=2))
