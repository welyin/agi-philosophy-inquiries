"""Recompute the amplitude holdout using published monitor and detector counts."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def transition(v, row, physics, detuning, phase_sign=1):
    # Both resonant rotations and the intervening free flight use angular units.
    _, _, _, _, u2, u4, phase = row
    vmat = 1 / (physics["z0_um"]*1e-6*(physics["a4"]-physics["a2"]))
    delta = 2*np.pi*detuning
    tau = physics["drive_length_m"]/v
    drift = delta*physics["free_length_m"]/v/2
    angles = []
    for u in [u2,u4]:
        coupling = u*1e-3*vmat
        rate = np.hypot(coupling,delta)
        cosine = np.cos(rate*tau/2)
        sine = np.sin(rate*tau/2)/rate
        angles.append((cosine-1j*delta*sine,-1j*coupling*sine))
    a1,b1 = angles[0]
    a2,b2 = angles[1]
    ph = phase_sign*np.deg2rad(phase)
    upper = b2*np.exp(1j*ph-1j*drift)*a1 + a2.conj()*np.exp(1j*drift)*b1
    return abs(upper)**2


def kernels(data, model, detuning=None, phase_sign=1, step=0.002):
    p = data["physics"]
    lo,hi = p["speed_range_m_s"]
    v = np.arange(lo+step/2,hi,step)
    if model == "spectrum":
        x = (v-p["spectrum_shift_m_s"])/p["spectrum_a_m_s"]
        weights = x*x*np.exp(-x*x/2)
    else:
        frac = {"lower_edge_empty":0,"lower_edge_half":0.5,"lower_edge_full":1}[model]
        bins = np.array(p["aperture_background_corrected_bins"])
        density = np.r_[frac*bins[0,2],bins[1:7,2],bins[-1,2]-bins[-2,2]]
        weights = density[(v-lo).astype(int)]
    if detuning is None:
        detuning = p["read_frequency_Hz"]-p["theory_line_Hz"]
    return np.asarray([np.average(transition(v,row,p,detuning,phase_sign),weights=weights)
                       for row in data["drive"]])


def bounded_high_ratio(data, donor_flux, high_id):
    """Outer enclosure with arbitrary speed density within each aperture bin."""
    p=data["physics"]
    beams=np.array(p["aperture_background_corrected_bins"])[:,2]
    width=np.array(p["aperture_bin_widths_mcps"])
    low,high=beams-width,beams+width
    mass_min=np.r_[0,low[1:7],low[7]-high[6]]
    mass_max=np.r_[high[0],high[1:7],high[7]-low[6]]
    vel=np.arange(5,13)[:,None]+np.linspace(0,1,501)
    detuning=p["read_frequency_Hz"]-p["theory_line_Hz"]
    delta=2*np.pi*detuning
    vmat=1e3/(p["z0_um"]*(p["a4"]-p["a2"]))
    def samples_and_bound(r):
        prob=transition(vel,r,p,detuning)
        # Duhamel bound for each SU(2) rotation and the intervening free flight.
        slope=(p["drive_length_m"]*(np.hypot(vmat*r[4],delta)+np.hypot(vmat*r[5],delta))+
               p["free_length_m"]*abs(delta))/vel[:,0]**2
        return prob,slope*0.001
    donors=[row for row in data["drive"] if row[0] in data["calibration_ids"]]
    coeff=donor_flux/donor_flux.sum()
    prob_d,gap_d=tuple(sum(w*a for w,a in zip(coeff,components))
                       for components in zip(*(samples_and_bound(r) for r in donors)))
    prob_h,gap_h=samples_and_bound(next(r for r in data["drive"] if r[0]==high_id))
    def boundary(upper):
        left,right=0.,4.
        for _ in range(60):
            k=(left+right)/2
            residual=prob_h-k*prob_d
            err=gap_h+k*gap_d
            y=residual.max(axis=1)+err if upper else residual.min(axis=1)-err
            mass=np.where(y>0,mass_max,mass_min) if upper else np.where(y>0,mass_min,mass_max)
            if mass@y>0:
                left=k
            else:
                right=k
        return right if upper else left
    return np.array([boundary(False),boundary(True)])


def summarize(data):
    zeros = np.array([row[1:] for row in data["zeros"]])
    t0,n0,m0,tb,nb,mb = zeros.sum(axis=0)
    assert n0==2547 and abs(t0-141997)<0.2
    rows = data["drive"]
    time = np.array([r[1] for r in rows])
    ids = [r[0] for r in rows]
    mask = np.array([key in data["calibration_ids"] for key in ids])
    counts = np.r_[n0,m0,nb,mb,[r[2] for r in rows],[r[3] for r in rows]]

    def calculate(z, transfer):
        dz,mz,bd,bm = z[:4]
        n,m = np.split(z[4:],2)
        reference = (dz-t0*bd/tb)/(mz-t0*bm/tb)
        flux = m-time*bm/tb
        signal = n-time*bd/tb
        observed = 1-signal/(reference*flux)
        cal = (reference*flux[mask].sum()-signal[mask].sum())/(
            reference*(flux[mask]*transfer[mask]).sum())
        predicted = cal*transfer
        return np.r_[cal,observed,predicted,observed-predicted]

    kernel = kernels(data,"spectrum")
    central = calculate(counts,kernel)
    gradient = np.array([calculate(counts+1j*eps,kernel).imag/1e-20 for eps in
                         np.eye(len(counts))*1e-20]).T
    cov = (gradient*counts)@gradient.T
    widths=np.sqrt(np.diag(cov))
    obs,pred,diff=np.split(central[1:],3)
    eobs,epred,ediff=np.split(widths[1:],3)
    details=[]
    for j,row in enumerate(rows):
        details.append({"id":row[0],"u_mean_mm_s":(row[4]+row[5])/2,"P":kernel[j],
                        "observed_drop":obs[j], "observed_width":eobs[j],
                        "predicted_drop":pred[j],"predicted_width":epred[j],
                        "residual_obs_minus_pred":diff[j],"residual_width":ediff[j],
                        "residual_standard_units":diff[j]/ediff[j]})
    high=ids.index("4.002")
    variants={}
    for model in ["lower_edge_empty","lower_edge_half","lower_edge_full"]:
        res=calculate(counts,kernels(data,model))
        variants[model]={"calibrated_C":res[0],"highest_predicted_drop":res[1+len(rows)+high]}
    fine=kernels(data,"spectrum",step=0.001)
    isotropic=kernels(data,"spectrum",detuning=0)
    phaseflip=kernels(data,"spectrum",phase_sign=-1)
    assert np.max(abs(fine-kernel))<1e-6
    donor_flux=(counts[4+len(rows):]-time*mb/tb)[mask]
    average_donor=np.average(obs[mask],weights=donor_flux)
    upper_ratio=bounded_high_ratio(data,donor_flux,"4.002")
    extreme=np.ones(len(rows))
    extreme[high]=upper_ratio[1]
    def upper_residual(z):
        return calculate(z,extreme)[1+2*len(rows)+high]
    der=np.array([upper_residual(counts+1j*eps).imag/1e-20 for eps in np.eye(len(counts))*1e-20])
    # Candidate bound D<=C independent of the speed density, conditional on its
    # two-level interpretation and a positive factorized contrast.
    ceilings = [{"C":c,"highest_excess_over_ceiling": obs[high]-c,
                 "excess_in_observation_widths": (obs[high]-c)/eobs[high]}
                for c in data["reference_candidates_3882"]]
    return {"zero_total_s":t0,"zero_detector":n0,"zero_monitor":m0,
            "control_background_detector_per_s":nb/tb,"control_background_monitor_per_s":mb/tb,
            "calibrated_C":central[0],"calibrated_C_conditional_width":widths[0],
            "rows":details,"empirical_aperture_edge_sensitivity":variants,
            "aperture_box_any_within_bin_density":{"high_to_donor_P_ratio":upper_ratio.tolist(),
                                                   "donor_central_drop":average_donor,
                                                   "high_predicted_central_range":(average_donor*upper_ratio).tolist(),
                                                   "excess_over_upper_using_central_input":upper_residual(counts),
                                                   "conditional_width_at_fixed_upper_ratio":np.sqrt((der*counts)@der)},
            "max_kernel_change_if_on_resonance":np.max(abs(kernel-isotropic)),
            "max_kernel_change_reversing_phase_sign":np.max(abs(kernel-phaseflip)),
            "max_kernel_change_halving_integration_step":np.max(abs(kernel-fine)),
            "summer_analogue_of_3882_ceiling_test":ceilings}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return round(float(v),8) if isinstance(v,(float,np.floating)) else v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    out=rounded(summarize(d))
    path=HERE/"results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print("3883 OK",out["calibrated_C"],out["rows"][2]["residual_standard_units"])
