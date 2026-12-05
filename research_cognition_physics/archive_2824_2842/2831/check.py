"""Pole-to-two-Higgs transport, finite real bin, and inclusive first-hit resolution."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scalar_vertex_inputs(source, old):
    masses=np.array(old["masses_C_A_H_GeV"])
    etas=[np.array(x["all_radial_portals"]) for x in old["cases"]]
    n=np.array([2,1,1,2,1,1])
    v=source["vev_GeV"]
    tri=n*v**3*(etas[1]**3-etas[0]**3)/(16*math.pi**2)
    bubble=-n*v*(etas[1]**2-etas[0]**2)/(32*math.pi**2)
    return masses,tri,bubble


def vertex_transfer(s, sh, m, tri, bubble, order):
    z,w=leggauss(order)
    x=(1+z)/2
    w=w/2
    y=(1-x[:,None])*x[None,:]
    a=x[:,None]; c=1-a-y
    area=(1-a)*w[:,None]*w[None,:]
    out=0.
    for mass,t,b in zip(m,tri,bubble):
        den=mass**2-sh*(a*y+c*(a+y))
        newden=mass**2-s*a*y-sh*c*(a+y)
        # Subtracted integrals on two physical h legs and one off-shell h.
        dc=np.sum(area*(s-sh)*a*y/(den*newden))
        db=np.sum(w*np.log((mass**2-sh*x*(1-x))/(mass**2-s*x*(1-x))))
        out+=t*dc+b*db
    return float(out)


def run():
    cfg=read(ROOT/"inputs.json"); weak=read(ROOT/cfg["weak_window"])
    old=read(ROOT/cfg["old_potentials"]); scalar=read(ROOT/cfg["scalar_inputs"])
    M=weak["nominal_W_mass_GeV"]; E=weak["sqrt_s_GeV"]; s=E**2
    mm=weak["muon_mass_GeV"]; me=weak["electron_mass_GeV"]
    N=weak["beam_pairs_per_block"]; lum=weak["fiducial_exposure_GeV2"]
    mh=scalar["higgs_mass_GeV"]; sh=mh**2; v=scalar["vev_GeV"]
    gh=3*sh/v; g=2*M/v; L0=weak["nominal_tree_g"]
    old_trigger=weak["muon_track_threshold_GeV"]
    broad=cfg["broad_candidate_mass_min_each_GeV"]
    mu_max=lambda minmass:(s+mm**2-4*minmass**2)/(2*E)
    assert mu_max(broad)<old_trigger and mu_max(mh)<old_trigger
    lo,hi=cfg["reconstructed_pair_mass_GeV"]; high_u=hi**2; low_u=lo**2; uc=270.**2
    # A balanced HH-rest witness in physical phase space.
    other_E=E-math.sqrt(uc)
    pmu=(other_E**2-mm**2)/(2*other_E); emu=other_E-pmu
    ein=(s-me**2)/(2*E); el=E-ein
    cos_angle=(2*ein*emu-mm**2-8000)/(2*ein*pmu)
    z2=2*(el*pmu-ein*pmu*cos_angle)-me**2
    assert -1<cos_angle<1 and cfg["new_muon_energy_GeV"][0]<emu<cfg["new_muon_energy_GeV"][1]
    za,zb=cfg["muon_transfer_and_missing_neutrino_transfer_GeV2"]; assert za<z2<zb
    mass,tri,bubble=scalar_vertex_inputs(scalar,old)
    pole=old["three_pole_residue_difference_over_SM_tree"]*gh
    transfer=vertex_transfer(uc,sh,mass,tri,bubble,40)
    assert abs(transfer-vertex_transfer(uc,sh,mass,tri,bubble,24))<1e-10
    deriv=float(np.sum(abs(tri)/(24*(mass**2-(high_u+sh)/4)**2)
                       +abs(bubble)/(6*(mass**2-high_u/4))))
    vertex_max=abs(pole+transfer)+max(uc-low_u,high_u-uc)*deriv
    assert min(mass)**2>(high_u+sh)/4 and max(abs(pole+vertex_transfer(u,sh,mass,tri,bubble,32))
                                              for u in (low_u,high_u))<vertex_max
    # Max absolute amplitude of currents with the two unitary-gauge numerators.
    emax=cfg["all_lepton_energy_upper_GeV"]; mn=cfg["neutral_external_mass_bound_GeV"]
    qnorm=math.sqrt(2*emax**2+zb)
    currents=16*emax**2*(1+(mm+mn)*qnorm/(2*M**2))*(1+(me+mn)*qnorm/(2*M**2))
    phspace=(high_u-low_u)*(E-lo)**2/((2*math.pi)**2*(8*math.pi)**3)
    slope=2*math.sqrt(N/(2*N-1))*math.exp((N-1)*math.log1p(-1/(2*N-1)))
    ticket=cfg["illustrative_raw_probability_error"]
    def mark(vertex):
        amplitude=(g*g/2)*(g*M)*vertex*currents/((M*M+za)**2*(low_u-sh))
        # Spin average bounded by 4 times maximal individual norm. No 1/2! discount.
        cross=4*amplitude**2*phspace/(2*(s-me**2)*(1-1e-12))
        return {"difference_norm_squared_GeV_minus2_upper":cross,
                "first_lock_difference_upper":slope*math.sqrt(lum*cross),
                "necessary_exposure_multiple_for_two_ticket_errors":(2*ticket/(slope*math.sqrt(lum*cross)))**2}
    pole_bound=mark(abs(pole)); vertex_bound=mark(vertex_max)
    assert max(pole_bound["first_lock_difference_upper"],vertex_bound["first_lock_difference_upper"]) < 2*ticket
    regular_needed=(2*ticket-vertex_bound["first_lock_difference_upper"])/(slope*math.sqrt(lum))
    return {"v_compatible_tree_g":g,"old_weak_rate_factor_at_fixed_M":(g/L0)**4,
            "old_trigger_muon_max_on_pole_and_wide_tag_GeV":[mu_max(mh),mu_max(broad)],
            "open_row_muon_E_cosine_second_z":[emu,cos_angle,z2],"source_1791_pole_delta_GeV":pole,
            "subtracted_inert_vertex_transfer_GeV":transfer,"inert_vertex_delta_at_270_GeV":pole+transfer,
            "inert_vertex_derivative_upper_per_GeV":deriv,"inert_vertex_delta_whole_bin_upper_GeV":vertex_max,
            "phase_space_GeV4_upper":phspace,"finite_lock_lipschitz":slope,"pole_only":pole_bound,
            "one_loop_vertex_only":vertex_bound,"necessary_other_amplitude_norm_GeV_minus1":regular_needed}


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--write",action="store_true")
    result=run(); output=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if p.parse_args().write:
        (ROOT/"results.json").write_text(output,encoding="utf-8")
    print(output,end="")
