"""Optical spring from loss on a stored dual-rail excitation."""
import argparse
import json
from math import ceil, cos, exp, expm1, floor, fsum, isclose, log, log1p, pi, sin, sqrt
from pathlib import Path

HERE=Path(__file__).resolve().parent


def kernel(u,m):
    # u=(Delta+Omega)/kappa, m=2 Omega/kappa; kappa is the energy linewidth.
    a=.25+u*u
    b=.25+(u-m)**2
    return 1/a-1/b, u/a+(u-m)/b


def get_response(u,m,x,y):
    d,s=kernel(u,m)
    return x*d-2*y*s, x*s+y*d/2


def two_damping_inversion(m,minus,plus):
    a,b=kernel(-.5,m)
    c,d=kernel(.5,m)
    det=2*(b*c-a*d)
    return (-2*d*minus+2*b*plus)/det, (a*plus-c*minus)/det


def binom_tail(n,p,k):
    """P(X>=k) by outward recurrence from the modal weight."""
    mode=min(n,floor((n+1)*p))
    terms=[(1.,mode)]
    w=1.
    for i in range(mode,n):
        w*= (n-i)/(i+1)*p/(1-p)
        if w==0: break
        terms.append((w,i+1))
    w=1.
    for i in range(mode,0,-1):
        w*=i/(n-i+1)*(1-p)/p
        if w==0: break
        terms.append((w,i-1))
    return fsum(w for w,i in terms if i>=k)/fsum(w for w,i in terms)


def compute():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    prev=json.loads((HERE/cfg["rail_data"]).read_text(encoding="utf8"))
    p=prev[cfg["r"]]
    m=2*p["f_m_GHz"]/p["k_total_GHz"]
    loss=-log1p(-p["p_r"])
    d0,s0=kernel(0,m)
    base=loss/d0
    rows={}
    for name,tan in [("dispersive",0.),("common_lag",cfg["illustrative_complex_quadrature"])]:
        x=loss/(d0-2*tan*s0)
        y=tan*x
        losses,phases=zip(*(get_response(u,m,x,y) for u in cfg["half_linewidth_offsets"]))
        xx,yy=two_damping_inversion(m,losses[0],losses[2])
        assert isclose(xx,x,rel_tol=1e-12) and isclose(yy,y,abs_tol=1e-15)
        rows[name]={"x":x,"y":y,"equal_exposure_damping":losses,"phase":phases,
                    "odd_phase":phases[2]-phases[0],
                    "positive_signal_survival":list(map(lambda v: exp(-v),losses))}
    dminus,sminus=kernel(-.5,m)
    dplus,splus=kernel(.5,m)
    phase_coeff=[]
    for aa,bb in [(1,0),(0,1)]:
        x,y=two_damping_inversion(m,aa,bb)
        phase_coeff.append(x*(splus-sminus)+.5*y*(dplus-dminus))
    # Equal intracavity fluence, same coupling and pulse profile on all settings.
    hz=p["k_total_GHz"]
    omega=p["f_m_GHz"]
    powers=[(.25+(u-m/2)**2)/(.25+(m/2)**2) for u in cfg["half_linewidth_offsets"]]
    delta=rows["dispersive"]["odd_phase"]
    q=(1+cfg["fringe_visibility_assumed"]*sin(delta/2))/2
    small=cfg["example_second_arm_trial_count"]
    kl=q*log(2*q)+(1-q)*log(2*(1-q))
    n=cfg["design_retained_counts"]
    threshold=ceil(n/2+.83*sqrt(n))
    alpha=binom_tail(n,.5,threshold)
    beta=1-binom_tail(n,q,threshold)
    pulse=cfg["example_flat_pulse_s"]
    # |(v/(1/4+v^2))'| <=4 for any v, two sidebands per setting.
    jitter=cfg["detuning_jitter_bound_MHz"]/(1000*hz)
    return {"dimensionless_sideband_spacing":m,"central_log_loss":loss,"scenarios":rows,
            "phase_difference_coefficients_on_two_dampings":phase_coeff,
            "incident_energy_fJ_for_equal_fluence":[p["E_read_fJ"]*r for r in powers],
            "absolute_odd_phase_error_bound_for_two_offset_errors_rad":16*base*jitter,
            "extra_unitary_possible_phase_separation":2*cfg["extra_phase_per_setting_rad"],
            "conditional_nominal_mean_frequency_shift_difference_Hz":delta/(2*pi*pulse),
            "conditional_fractional_stiffness_difference_first_order":2*delta/(2*pi*pulse*omega*1e9),
            "ideal_fringe_coin_p":q,"lower_bound_equal_prior_error_at_old_count":(1-sqrt(small*kl/2))/2,
            "fixed_design":{"N":n,"minimum_correct":threshold,"type1":alpha,"type2":beta,
                            "live_days_at_old_triple_rate":n*cfg["period_s"]/cfg["triple_success_per_trial"]/86400}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for u,v in zip(a,b): compare(u,v)
    else:
        assert isclose(a,b,rel_tol=1e-12,abs_tol=1e-15),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    x=compute()
    if parser.parse_args().check:
        compare(x,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3738 susceptibility, two-loss reconstruction and fringe count power verified")
    else:
        print(json.dumps(x,indent=2))
