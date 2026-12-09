"""Compare mean spectral shift, time-translation covariance, and a resolved second pulse."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"inputs.json").read_bytes())


def numerical_channel(kind):
    freq=np.array(C["angular_frequency_in"])
    k=C["central_scale"][0]/C["central_scale"][1]
    branches=np.array(C["branch_fractions"])
    dt=np.pi*C["dimensionless_time_over_pi"]
    if kind=="multiplicative":
        outs=branches[:,None]*k*freq[None,:]
    else:
        outs=k*freq[None,:]+(branches[:,None]-1)*k*C["optical_anchor"]
    labels,ix=np.unique(outs.round(8),return_inverse=True)
    ix=ix.reshape(outs.shape)
    output_h=np.diag(labels)
    input_h=np.diag(freq)
    ks=[]
    for row in ix:
        op=np.zeros((len(labels),len(freq)))
        op[row,np.arange(len(freq))]=1/np.sqrt(len(ix))
        ks.append(op)
    v=np.vstack(ks)
    h_out_total=np.kron(np.eye(len(ix)),output_h)
    np.testing.assert_allclose(v.T@h_out_total@v,k*input_h)
    avg_res=np.linalg.norm((h_out_total/k)@v-v@input_h,ord=2)
    def send(rho):
        return sum(op@rho@op.T for op in ks)
    initial=np.ones((2,2))/2
    ui=np.diag(np.exp(-1j*dt*freq))
    uo=np.diag(np.exp(-1j*dt*labels/k))
    diff=send(ui@initial@ui.conj().T)-uo@send(initial)@uo.conj().T
    trace_distance=sum(abs(np.linalg.eigvalsh(diff)))/2
    expected=abs(np.sin(np.diff(freq)[0]*dt*(branches[1]-1)/2)) if kind=="multiplicative" else 0.
    assert abs(trace_distance-expected)<1e-12
    return {"lines_by_branch":outs.tolist(),"centroids":outs.mean(axis=0).tolist(),
            "transfer_residual_norm_no_environment_gauge":avg_res,
            "two_line_time_translation_trace_distance":trace_distance}


def des_dispersion():
    source = json.loads((HERE / "des_scatter.json").read_bytes())
    settings = source["grid"]
    exponent = np.linspace(settings["first"], settings["last"], settings["count"])
    scatter = {name: np.asarray(data["positive_column_medians"])
               for name, data in source["bands"].items()}
    for medians in scatter.values():
        assert medians.shape == exponent.shape and np.all(medians > 0)
    aggregate = np.mean([scatter[name] for name in ("r", "i", "z")], axis=0)
    best, runner_up = np.argsort(aggregate)[:2]
    near_zero = np.argmin(abs(exponent))
    ri = np.argmin((scatter["r"] + scatter["i"]) / 2)
    return {"band_minimum_exponent": {b: float(exponent[np.argmin(v)]) for b, v in scatter.items()},
            "pooled_best_and_second_exponents": exponent[[best, runner_up]].tolist(),
            "pooled_best_and_second_scatter": aggregate[[best, runner_up]].tolist(),
            "near_zero_exponent_and_pooled_scatter": [float(exponent[near_zero]), float(aggregate[near_zero])],
            "selected_on_ri_exponent": float(exponent[ri]),
            "z_scatter_at_ri_choice_and_near_zero": scatter["z"][[ri, near_zero]].tolist()}


def run():
    z=C["example_redshift"]
    dt=C["rest_separation_days"]
    ref=dt*(1+z)
    times=ref/np.array(C["branch_fractions"])
    fit=C["observed_source"]
    scaling=(1+z)**fit["b"]
    logz=np.log1p(z)
    return {"DES_free_dispersion_scan":des_dispersion(),
            "fixed_offsets":numerical_channel("additive"),"fractional_slopes":numerical_channel("multiplicative"),
            "two_pulse_days":{"common_scale":ref,"slope_branches":times.tolist(),
                              "slope_mean":times.mean(),"slope_standard_deviation":times.std()},
            "DES_fitted_exponent_at_example_z":{"observed_over_rest_model_ratio":scaling,
               "stat_width_linearized":scaling*logz*fit["stat_width"],
               "systematic_width_linearized":scaling*logz*fit["systematic_width"],
               "relative_to_common_stretch":scaling/(1+z)}}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=run()
    if parser.parse_args().check:
        verify(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3246: common spectral centroids, distinguishable timing and DES finite-range comparison")
