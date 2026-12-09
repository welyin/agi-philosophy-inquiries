"""State-dependent velocity weights invisible to the undriven filter totals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def zero_mean_median_contrast(kernel, weights):
    """Maximise <h K> under <h>=0 and -1 <= h <= 1 on this grid."""
    order = np.argsort(kernel, kind="stable")
    mid = np.searchsorted(np.cumsum(weights[order]), 0.5)
    h = np.zeros_like(kernel)
    h[order[:mid]] = -1.
    h[order[mid+1:]] = 1.
    h[order[mid]] = -np.dot(weights,h)/weights[order[mid]]
    assert abs(h[order[mid]]) <= 1.000000001
    return h


def run(cfg, step):
    vf, drive = cfg["velocity"], cfg["drive"]
    lo,hi = vf["range_m_s"]
    edges=np.linspace(lo,hi,round((hi-lo)/step)+1)
    v=(edges[:-1]+edges[1:])/2
    dv=v-vf["cutoff_m_s"]
    weights=dv**2*np.exp(-0.5*(dv/vf["scale_m_s"])**2)
    weights/=weights.sum()
    angle=np.pi*drive["full_flip_at_m_s"]/(2*v)
    kernels=np.array([np.sin(angle)**2,np.sin(drive["second_amplitude_fraction"]*angle)**2])
    expected=kernels@weights
    data=cfg["filter_fits_four_states"]
    q=np.array(data["V"])
    # The perturbation sums to zero both before and after the analyser, in every speed bin.
    u=np.array([-q[1]/q[0], 1., 0., q[1]/q[0]-1])
    assert abs(u.sum())<1e-12 and abs(q@u)<1e-12
    sample=cfg["constructed_joint_fit_example"]
    r=np.array(sample["off_two_filter_probability"])
    contrast=sample["central_fitted_shape_coefficient_used_as_design_input"]
    raw=np.r_[r[:3]/q[:3], (r[1]-contrast)/q[1]]
    p_anchored=raw/raw.sum()
    assert np.all(p_anchored>=data["I_lower"]) and np.all(p_anchored<=data["I_upper"])
    assert np.all(r>=data["combined_lower"]) and np.all(r<=data["combined_upper"])
    assert np.allclose(q*p_anchored/(q@p_anchored),r)
    assert abs((q[1]-q[3])*(p_anchored[1]-p_anchored[3])/(q@p_anchored)-contrast)<1e-12
    centred=kernels-expected[:,None]
    residual=centred[1]-centred[0]*((weights*centred[0])@centred[1])/((weights*centred[0])@centred[0])
    h_half=residual/np.max(np.abs(residual))
    assert abs(weights@h_half)<1e-12 and abs((weights*h_half)@kernels[0])<1e-12
    experiments={}
    for name,p,h in [
        ("four_state_single_filter_centres",np.array(data["I"]),zero_mean_median_contrast(kernels[0],weights)),
        ("matched_full_pulse_extra_half_drive",p_anchored,h_half)
    ]:
        dose=np.min(p[u!=0]/abs(u[u!=0]))
        off=q@p
        results=[]
        for sign in (-1.,0.,1.):
            pv=p[:,None]+sign*dose*u[:,None]*h[None,:]
            assert np.min(pv)>-1e-12 and np.allclose(pv.sum(axis=0),1.)
            assert np.allclose(pv@weights,p) and np.allclose(q@pv,off)
            assert np.allclose((q[:,None]*pv)@weights,q*p)
            dip=(q[1]-q[3])*(kernels@((pv[1]-pv[3])*weights))/off
            results.append(dip.tolist())
        if name.startswith("matched"):
            assert abs(results[0][0]-results[2][0])<1e-12
        experiments[name]={"I":p.tolist(),"IV_off_state_population":(q*p/off).tolist(),
                           "baseline_throughput_in_chosen_units":float(off),
                           "dip_rows_minus_base_plus_cols_full_half":results,
                           "difference_percentage_points_full_half":(100*(np.array(results[2])-results[0])).tolist()}
    anchored=experiments["matched_full_pulse_extra_half_drive"]["dip_rows_minus_base_plus_cols_full_half"]
    through=np.array([1.-np.array(anchored[i]) for i in (0,2)])
    half_to_full=through[:,1]/through[:,0]
    conditional=through[:,1]/through.sum(axis=1)
    count_cfg=cfg["count_design"]
    gap=abs(conditional[0]-conditional[1])
    n_min=int(np.ceil(2*np.log(1/count_cfg["one_sided_wrong_choice_bound"])/gap**2))
    pairs={"half_over_full":half_to_full.tolist(),"half_given_any":conditional.tolist(),
           "fixed_total_counts_Hoeffding":n_min,
           "example_rate_full_half_per_s":(count_cfg["example_off_rate_s"]*through).tolist(),
           "expected_equal_livetime_days_total":(2*n_min/(through.sum(axis=1)*count_cfg["example_off_rate_s"]*86400)).tolist()}
    return {"delta_v_m_s":step,"mean_flip_full_half":expected.tolist(),"models":experiments,
            "matched_pair_alternating_equal_exposure":pairs}


def matches(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(matches(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(matches(a,b) for a,b in zip(x,y))
    return np.isclose(x,y,rtol=1e-10,atol=3e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    parser.add_argument("--pdf",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    if args.pdf:
        assert hashlib.sha256(args.pdf.read_bytes()).hexdigest()==cfg["pdf_sha256"]
    step=cfg["velocity"]["step_m_s"]
    result={"reference_grid":run(cfg,step),"half_step":run(cfg,step/2)}
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    else:
        assert matches(result,json.loads(out.read_text(encoding="utf8")))
        print("3882 independent OK")
