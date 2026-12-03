"""Fixed conformal diamond, shared Maxwell register and the same finite local probe protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))


def waist_measure():
    c,weights=np.polynomial.legendre.leggauss(21)
    phis=2*np.pi*np.arange(48)/48
    z=c[:,None]
    xy=np.sqrt(1-z*z)
    xyz_sq=(xy*np.cos(phis)*xy*np.sin(phis)*z)**2
    ratio=np.sum((1-P["conformal_strength"]*xyz_sq)*weights[:,None])/(2*len(phis))
    assert abs(ratio-.96)<1e-13
    return ratio


def verify_energy():
    """Mode-independent local Maxwell density; the two-form, not orthonormal E, is held fixed."""
    rng=np.random.default_rng(2648)
    eta=np.diag([-1.,1.,1.,1.])
    max_error=0.
    for factor in np.linspace(np.sqrt(38/45),1,11):
        tensor=rng.normal(size=(4,4))
        tensor-=tensor.T.copy()
        reference=-np.sum(tensor*(eta@tensor@eta))/4
        metric=eta*factor**2
        inv=np.linalg.inv(metric)
        transformed=-np.sqrt(-np.linalg.det(metric))*np.sum(tensor*(inv@tensor@inv))/4
        error=abs(reference-transformed)
        max_error=max(max_error,error)
        EB2=rng.uniform(.2,2.6)
        local_u=EB2/factor**4
        assert abs(factor*local_u*factor**3-EB2)<2e-14
    assert max_error<1e-12


def quanta(omega,beta,delta,g,tau):
    """A pulse is applied unchanged even when its free-energy mismatch is nonzero."""
    n=np.arange(1,P["occupation_cutoff"]+1,dtype=float)
    geom=np.exp(-beta*omega)
    p_prev=(1-geom)*geom**(n-1)
    omega_sq=g*g*n+(delta/2)**2
    probability=g*g*n/omega_sq*np.sin(tau*np.sqrt(omega_sq))**2
    down=np.sum(p_prev*probability)
    up=np.sum(p_prev*geom*probability)
    assert down>1e-6 and abs(up/down-geom)<1e-12
    return up,down,geom**P["occupation_cutoff"]


def run():
    verify_energy()
    Lx=np.sqrt(P["Lx_squared"])
    Ly=np.sqrt(P["Ly_squared"])
    M=P["M"]
    def frequency(m,n):
        return np.pi*np.hypot(m/Lx,n/Ly)
    modes={"low":(M,M),"high":(2*M,M)}
    low,high=[frequency(*modes[k]) for k in ("low","high")]
    diamond_redshift=np.sqrt(1-P["conformal_strength"]/27)
    assert np.isclose(low/high,diamond_redshift)
    beta=P["central_beta_times_gap"]/high
    lo,hi=np.array(P["cutoff_multipliers_of_gap"])*high
    ms=np.arange(1,int(hi*Lx/np.pi)+1)[:,None]
    ns=np.arange(1,int(hi*Ly/np.pi)+1)[None,:]
    all_freq=frequency(ms,ns)
    register=all_freq[(all_freq>=lo)&(all_freq<=hi)]
    occ=1/np.expm1(beta*register)
    entropy=np.sum(beta*register*occ-np.log(-np.expm1(-beta*register)))
    energy=np.sum(register*occ)
    assert len(register)>2 and lo<low<high<hi
    def profile(mode,x,y):
        m,n=mode
        return np.sin(m*np.pi*(.5+x/Lx))*np.sin(n*np.pi*(.5+y/Ly))
    r=P["observing_radius"]
    pts={"axis":(r,0.),"diagonal":(r/np.sqrt(3),r/np.sqrt(3))}
    denom=np.sqrt(high)*abs(profile(modes["high"],*pts["axis"]))
    rows={}
    for geometry in ("flat","conformal"):
        rows[geometry]={}
        for site,point in pts.items():
            factor=diamond_redshift if geometry=="conformal" and site=="diagonal" else 1.
            assert P["proper_pulse_duration"]/factor<2*(P["R"]-r)
            rows[geometry][site]={}
            for label,mode in modes.items():
                omega=frequency(*mode)
                amp=profile(mode,*point)
                assert abs(amp)>.6
                local_omega=omega/factor
                delta=high-local_omega
                g=P["axis_high_mode_coupling"]*np.sqrt(omega)*abs(amp)/denom/factor**2
                up,down,tail=quanta(omega,beta,delta,g,P["proper_pulse_duration"])
                rows[geometry][site][label]=dict(coordinate_frequency=omega,profile=amp,
                    physical_frequency=local_omega,detuning_over_gap=delta/high,
                    fixed_dipole_local_coupling=g,probability_ground_to_excited=up,
                    probability_excited_to_ground=down,ratio=up/down,
                    switching_work_per_up_in_gap_units=delta/high,
                    absolute_probability_cutoff_error=tail)
    x=rows["flat"]["diagonal"]["low"]
    y=rows["conformal"]["diagonal"]["low"]
    assert abs(x["ratio"]-y["ratio"])<2e-14
    delta_abs=abs(x["probability_excited_to_ground"]-y["probability_excited_to_ground"])
    assert delta_abs>2*P["per_probability_total_error"]
    prob_fail=16*np.exp(-2*P["number_queries_each"]*P["sampling_probability_error"]**2)
    assert prob_fail<.002
    return dict(round=2648,area_ratio=waist_measure(),local_area_ratio_on_diagonal=diamond_redshift**2,
        local_temperature_axis_over_diagonal=diamond_redshift,proper_clock_diag_over_axis=diamond_redshift,
        omega_high=high,omega_low=low,central_temperature=1/beta,mode_count=len(register),
        register_energy_Killing=energy,occupation_sum=np.sum(occ),register_entropy_in_each_background=entropy,
        rows=rows,diagonal_low_transition_down_gap=delta_abs,
        clock_fractional_discrimination_half_margin=(1-diamond_redshift)/2,
        joint_sampling_failure_upper_for_eight_Bernoulli_means=prob_fail)


def tidy(v):
    if isinstance(v,dict): return {k:tidy(x) for k,x in v.items()}
    if isinstance(v,list): return [tidy(x) for x in v]
    if isinstance(v,(float,np.floating)): return round(float(v),9)
    return v


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    target=HERE/"results.json"
    if args.check:
        assert result==json.loads(target.read_text(encoding="utf-8-sig"))
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()