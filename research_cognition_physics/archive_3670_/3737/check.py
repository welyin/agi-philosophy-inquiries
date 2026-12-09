"""Hold out measured pulse settings and signed Stokes/anti-Stokes delays."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def box_contrast(y, error, coefficients):
    est = coefficients @ y
    box = abs(coefficients) @ error
    rss = np.linalg.norm(coefficients * error)
    return {"value":est, "one_box":box, "independent_sigma":rss,
            "ratio_to_box":est/box}


def endpoints(data):
    x, y, s = data.T
    x_span = x[-1] - x[0]
    slope = np.array([-1., 1.])/x_span
    ys, ss = y[[0,-1]], s[[0,-1]]
    interpolation = []
    for i in range(1, len(x)-1):
        a = (x[i]-x[0])/x_span
        y_pred = (1-a)*ys[0] + a*ys[1]
        interp = box_contrast(y[[0,i,-1]], s[[0,i,-1]], np.array([a-1,1,-a]))
        interpolation.append({"x":x[i],"predicted":y_pred,"measured":y[i],"residual":interp})
    return {"slope":box_contrast(ys,ss,slope),"interior":interpolation}


def thermal(a, arm):
    table = lambda name: np.asarray(a["sheets"]["FigS2"+name+"_dev"+arm]["data"])
    time,y,sy = table("a").T
    time = time * 1.e6
    pair = [np.argmin(abs(time-v)) for v in a["S2_early_us"]]
    late = np.flatnonzero(time >= a["S2_late_start_us"])[[0,-1]]
    early_test = box_contrast(y[pair],sy[pair],np.array([-1,1]))
    late_test = box_contrast(y[late],sy[late],np.array([-1,1]))
    b,c = table("b"),table("c")
    inc_b = b[-1,0]-b[0,0]
    inc_c = c[-1,0]-c[0,0]
    coeff = np.array([inc_c/inc_b,-inc_c/inc_b,-1,1])
    stacked = np.vstack((b[[0,-1]],c[[0,-1]]))
    tested = box_contrast(stacked[:,1],stacked[:,2],coeff)
    return {"early_to_us":time[pair].tolist(), "early_increase":early_test,
            "late_to_us":time[late].tolist(),"late_change":late_test,
            "instant":endpoints(b),"delayed":endpoints(c),"instant_slope_predict_delayed_change":inc_c*(b[-1,1]-b[0,1])/inc_b,
            "observed_delayed_change":c[-1,1]-c[0,1],"extra_delayed_change":tested}


def fringes(a):
    raw=np.asarray(a["sheets"]["FigS6"]["data"])
    assert len(raw)==55 and len(np.unique(raw,axis=0))==55
    # Equal weight for each distinct delay, independent of how many repeats were archived.
    t,idx=np.unique(np.round(raw[:,0],9),return_inverse=True)
    aggregate=np.zeros((len(t),len(raw)))
    aggregate[idx,np.arange(len(raw))]=1/np.bincount(idx)[idx]
    diff=raw[:,1]-raw[:,3]
    # Rows/series may be correlated; a linearly propagated box does not require independence.
    rowbox=raw[:,2]+raw[:,4]
    rowsigma=np.hypot(raw[:,2],raw[:,4])
    d=aggregate@diff
    f=(a["frequency_GHz"][1]-a["frequency_GHz"][0])*1.e3
    carrier=2*np.pi*f*t
    rate=np.mean(1/np.asarray(a["T1_us"]))
    design=np.exp(-(t-t[0])*rate)[:,None]*np.stack((np.cos(carrier),np.sin(carrier)),axis=-1)
    train=t<=a["S6_train_end_us"]
    fit=np.linalg.pinv(design[train])@aggregate[train]
    beta=fit@diff
    predmat=design@fit
    pred=predmat@diff
    output=[]
    def local_fit(select):
        # A separate offset plus two quadratures, all quoted at t[0] after removing T1 loss.
        local = np.column_stack((np.ones(select.sum()),design[select]))
        left = np.linalg.pinv(local)[1:]
        center = left@d[select]
        width = (aggregate@rowbox)[select]
        vertices = np.array(list(itertools.product((-1.,1.),repeat=len(width))))
        noise = (vertices*width)@left.T
        radius = np.max(np.linalg.norm(noise,axis=1))
        amplitude = np.linalg.norm(center)
        # Continuous enclosure when *printed decimal rounding* is the only calibration error.
        tau = np.array(a["T1_us"])
        rates = [np.mean(1/(tau+0.05)),np.mean(1/(tau-0.05))]
        delay = t[select]-np.mean(t[select])
        local_carrier = np.stack((np.cos(2*np.pi*f*delay),np.sin(2*np.pi*f*delay)),axis=-1)
        centered_design = np.exp(-rate*delay)[:,None]*local_carrier
        recovery = np.linalg.pinv(np.column_stack((np.ones(len(delay)),centered_design)))[1:]
        dr = max(abs(r-rate) for r in rates)
        row_drift = np.exp(rates[1]*abs(delay))*abs(delay)*(dr+2*np.pi*0.1)
        eta = np.linalg.norm(recovery,ord=2)*np.linalg.norm(row_drift)
        assert 0 < eta < 1
        local_center = recovery@d[select]
        local_noise = (vertices*width)@recovery.T
        lower = max(0., np.linalg.norm(local_center)-max(np.linalg.norm(local_noise,axis=1)))
        upper = max(np.linalg.norm(local_center+local_noise,axis=1))
        elapsed = np.mean(t[select])-t[0]
        return {"amplitude_at_common_time":amplitude,"phase_radians":np.arctan2(center[1],center[0]),
                "rounded_freq_T1_error_box_amplitude_bounds":[lower*np.exp(rates[0]*elapsed)/(1+eta),
                                                             upper*np.exp(rates[1]*elapsed)/(1-eta)],
                "relative_design_perturbation_bound":eta,
                "amplitude_lower":max(0.,amplitude-radius),
                "amplitude_upper":max(np.linalg.norm(center+noise,axis=1))}
    for select in [(~train)&(t<=a["S6_middle_end_us"]),t>a["S6_middle_end_us"]]:
        signs=np.sign(pred[select])
        assert np.all(signs!=0)
        avg=signs/select.sum()
        obs=avg@aggregate[select]
        cal=avg@predmat[select]
        err=(obs-cal)
        predsign_margin=abs(pred[select]) - abs(predmat[select])@rowbox
        observed_margin=abs(d[select])-aggregate[select]@rowbox
        protected=(predsign_margin>0) & (observed_margin>0)
        with_offset=signs-np.mean(signs)
        offset_weights=(with_offset @ aggregate[select])/sum(abs(with_offset))
        output.append({"range_us":t[select][[0,-1]].tolist(),"num_unique_times":int(select.sum()),
                       "free_local_phase_and_offset":local_fit(select),
                       "actual_same_minus_cross":d[select].tolist(),"predicted_same_minus_cross":pred[select].tolist(),
                       "correct_mean_signs":int(sum(signs*d[select]>0)),
                       "signs_protected_for_all_independent_boxes":int(np.sum(protected & (signs*d[select]>0))),
                       "predicted_signed_mean":cal@diff,"observed_signed_mean":obs@diff,
                       "contrast_ratio":(obs@diff)/(cal@diff),"obs_minus_pred":err@diff,
                       "residual_one_box":abs(err)@rowbox,"residual_zerocov_sigma":np.linalg.norm(err*rowsigma),
                       "fixed_sign_offset_free_observed_mean":offset_weights@diff,"offset_free_one_box":abs(offset_weights)@rowbox,
                       "max_abs_residual_in_boxes":max(abs(d[select]-pred[select])/(abs(aggregate[select]-predmat[select])@rowbox))})
    return {"frequency_MHz":f,"amplitude_T1_only_decay_per_us":rate,"training_points":int(train.sum()),
            "train_local_phase_and_offset":local_fit(train),
            "repeats_per_unique_time":np.bincount(idx).tolist(),"training_beta":beta.tolist(),"holdouts":output}


def encode(v):
    if isinstance(v,dict): return {k:encode(z) for k,z in v.items()}
    if isinstance(v,list): return [encode(z) for z in v]
    if isinstance(v,(float,np.floating)): return float(format(v,".9g"))
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    a=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    values=encode({"thermal":{arm:thermal(a,arm) for arm in ["A","B"]},"fringes":fringes(a)})
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != values:
            raise SystemExit("3737 mismatch")
        print("3737 main: OK")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
