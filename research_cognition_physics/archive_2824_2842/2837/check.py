import argparse
import json
import math
from pathlib import Path

import numpy as np


q=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text(encoding="utf8"))


def calculate():
    c=read(q/"inputs.json")
    m=1e-9*np.array(read(q/c["masses"])["light_neutral_masses_eV"])
    fit=read(q/c["neutral_fit"])
    r=fit["minimum_worst_majorana_fraction"]
    b=read(q/c["weak_beam"])
    rebase=read(q/c["common_scalar_rebase"])
    gstar=rebase["v_compatible_tree_g"]
    scale=(gstar/b["nominal_tree_g"])**4
    vev=2*b["nominal_W_mass_GeV"]/gstar
    assert abs(vev-246.22)<1e-10
    beam=read(q/c["weak_block"])["candidates"]["real_scale"]["nominal"]
    means=np.array(beam["bin_block_means"])*scale
    N=b["beam_pairs_per_block"]
    lock=lambda mean: -math.expm1(N*math.log1p(-mean/N))
    A=lock(means[0]+means[1]); first=A*means[0]/(means[0]+means[1]); third=lock(means[2])
    mh=c["higgs_mass_GeV"]
    g0=mh*float(np.dot(m,m))/(8*math.pi*vev**2)
    a=g0*(1+r**2)
    z=g0*(1+3*r**2)
    # All equal-mass neutral pairs have scalar/pseudoscalar kinematic factors
    # between (1-4 mmax^2/mh^2)^(3/2) and 1. Use Bernoulli to avoid rounding.
    phase_unc=6*(m.max()/mh)**2
    delta=z-a+(a+z)*phase_unc
    per=delta/c["common_other_higgs_width_lower_GeV"]
    max_h=b["beam_pairs_per_block"]*math.floor(b["sqrt_s_GeV"]/mh)
    hazard=max_h*per
    alpha=.5
    # Physical half-background pole masses of each neutral pair
    # is independent of any diagonalization convention.
    roots=np.linalg.eigvalsh(np.array([[alpha**2*r,alpha*math.sqrt(1-r*r)],
                                      [alpha*math.sqrt(1-r*r),-r]]))
    ratio_b=math.sqrt((alpha**2*r)**2+alpha**2*(1-r*r))
    assert z>a>0 and hazard<1e-8 and roots[0]<0<roots[1]
    return dict(common_weak_coupling=gstar,weak_rate_scaling=scale,remaining_relative_weak_rate_error_both_sides=1.04/scale-1,rebased_first_bin_unconditional_flip=first,rebased_third_bin_lock=third,vev_from_same_weak_scale_GeV=vev,dirac_comparison_partial_width_GeV=g0,
                constant_sterile_two_neutral_width_GeV=a,higgs_generated_sterile_two_neutral_width_GeV=z,
                absolute_width_gap_GeV=z-a,per_higgs_branching_gap_upper=per,
                full_beam_higgs_upper=max_h,maximum_any_ticket_gap_from_decay_flags=hazard,
                half_background_constant_sterile_mass_ratios=sorted(abs(roots).tolist()),
                half_background_generated_sterile_both_mass_ratio=ratio_b)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args();d=calculate();f=q/"results.json"
    if args.check:
        old=read(f)
        for k in d:np.testing.assert_allclose(d[k],old[k],rtol=2e-12,atol=1e-42)
    else:f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2837: two gauge-invariant Higgs sources for the same six-mode vacuum and their finite-beam signatures")
