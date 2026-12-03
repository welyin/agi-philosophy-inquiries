"""A two-species rail sorter and a returned phase from the existing matter splitters."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE/path).read_bytes())


def shift(charges,length,scalar=0.):
    # An arbitrary sector scalar from the physical pulse is deliberately retained.
    return np.diag(np.exp(1j*(charges*length+scalar*math.sin(length))))


def sorter(splitter,charges,scalar=0.):
    beta=math.acos(1/math.sqrt(3))
    other=math.pi-beta
    selective=math.pi*float(Fraction(load("inputs.json")["selective_translation_pi_units"]))
    def conjugate(t):
        return splitter.conj().T @ shift(charges,t,scalar) @ splitter
    def kick(t):
        k=conjugate(t)
        return k @ shift(charges,selective,scalar) @ k.conj().T
    full=kick(other) @ kick(beta)
    d=shift(charges,selective,scalar)
    minimal=conjugate(other) @ d @ conjugate(beta-other) @ d @ conjugate(-beta)
    overlap=full.conj().T @ minimal
    np.testing.assert_allclose(overlap,overlap[0,0]*np.eye(len(charges)),rtol=0,atol=1e-13)
    return minimal


def operation(t,charges,ell,scalar=0.):
    center=shift(charges,ell,scalar)
    return t.conj().T @ center @ t @ center.conj().T


def logical_measurement(u_h,u_l,zero_axis):
    # Program acts only on the second bin; each physical sector must return its spare rail.
    col_h,col_l=u_h[:,0],u_l[:,0]
    np.testing.assert_allclose(col_h[1:],0.,atol=1e-13)
    np.testing.assert_allclose(col_l[1:],0.,atol=1e-13)
    ordered=np.diag([col_l[0],col_h[0]])
    return ordered.conj().T @ zero_axis @ ordered


def rounded(x):
    return np.round(x,10).tolist()


def run():
    cfg=load("inputs.json")
    old=runpy.run_path(str(HERE/cfg["registered_two_rail_splitter"]))
    previous=runpy.run_path(str(HERE/cfg["original_material_readhead"]))
    old_tests=load(cfg["registered_return_tests"])["return_probabilities_conditioned_on_the_named_incoming_word"]
    old_settings=load(cfg["original_settings"])
    source=load(cfg["original_results"])
    b=old["balanced_splitter"]
    light_charges=np.arange(4)
    light_unit,heavy_unit=cfg["unit_wave_number_momenta_on_one_arm"]
    assert light_unit==1 and heavy_unit==3
    heavy_charges=np.array([0,heavy_unit])
    heavy_b=b(1)
    light_b=b(3)
    locked_b=b(3,locked=True)
    for matrix,k,key in [(heavy_b,3,"Dirac"),(light_b,1,"KG_one_body"),(locked_b,1,"KG_locked")]:
        probs=[old["read_inverse"](matrix,angle,k) for angle in (math.pi/3,2*math.pi/3)]
        np.testing.assert_allclose(probs,old_tests[key]["return_pi_over_3_then_2pi_over_3"],atol=1e-11)
    th,tl,locked=sorter(heavy_b,heavy_charges),sorter(light_b,light_charges),sorter(locked_b,light_charges)
    single=sorter(b(1),np.arange(2))
    np.testing.assert_allclose(abs(single[:,0])**2,[0,1],atol=1e-13)
    np.testing.assert_allclose(abs(tl[:,0])**2,[0,0,0,1],atol=1e-13)
    np.testing.assert_allclose(th,np.eye(2),atol=1e-13)
    np.testing.assert_allclose(abs(locked[:,0])**2,[1,0,0,0],atol=1e-13)
    # Grossly different heavy splitter, arbitrary global/azimuth phases: the sorter still returns it.
    q,beta=0.37,.81
    different_heavy=np.array([[math.cos(q),-math.sin(q)*np.exp(1j*beta)],
                              [math.sin(q)*np.exp(-1j*beta),math.cos(q)]])*np.exp(.2j)
    t_changed=sorter(different_heavy,heavy_charges,.73)
    gauge=np.diag(np.exp(1j*np.arange(4)*.54))
    l_changed=sorter(gauge @ light_b @ gauge.conj().T,light_charges,-.43)
    zero=previous["material_readhead"](0.,0.)
    # The same locked interaction may also be used by the final balanced parity analyser.
    pair_b=np.kron(heavy_b,locked_b)
    parity=np.diag([(-1)**(i+j) for i in range(2) for j in range(4)])
    physical_locked_zero=(pair_b.conj().T @ parity @ pair_b)[np.ix_([3,4],[3,4])]
    np.testing.assert_allclose(physical_locked_zero,zero,atol=2e-13)
    bell=np.array([1.,0.,0.,1.],complex)/math.sqrt(2)
    def readhead(theta,altern=False):
        ell=theta/3
        u_h=operation(th,heavy_charges,ell)
        u_l=operation(locked if altern else tl,light_charges,ell)
        return logical_measurement(u_h,u_l,zero)
    def corr(x,y,altern=False):
        return float(np.vdot(bell,np.kron(readhead(x,altern),readhead(y,altern))@bell).real)
    a=np.pi*np.array(old_settings["settings_a_in_pi"])
    z=np.pi*np.array(old_settings["settings_b_in_pi"])
    corr_matrix=np.array([[corr(x,y) for y in z] for x in a])
    sign=np.array([[1,1],[1,-1]])
    ideal=float(np.sum(sign*corr_matrix))
    competitor=sum(sign[i,j]*corr(x,y,True) for i,x in enumerate(a) for j,y in enumerate(z))
    np.testing.assert_allclose(corr_matrix,source["CHSH_four_expected_correlations_after_h_correction"],atol=2e-11)
    np.testing.assert_allclose([ideal,competitor],[2*math.sqrt(2),2],atol=5e-13)
    for theta in [*a,*z,math.pi/3,1.25,2.55]:
        p=readhead(theta)
        ref=previous["material_readhead"](0.,-theta/3)
        alternate=logical_measurement(operation(t_changed,heavy_charges,theta/3,.73),
                                      operation(l_changed,light_charges,theta/3,-.43),zero)
        np.testing.assert_allclose(p,ref,atol=2e-13)
        np.testing.assert_allclose(alternate,ref,atol=2e-13)
    # Opposite Ramsey sign at angles not used to fit or optimize the sorter.
    holdout=cfg["holdout_theta_pi_units"]*math.pi
    observed=corr(0.,holdout)
    assert abs(observed-.5)<1e-12
    ellmax=max(abs(x)/3 for x in [*a,*z])
    a_wrong=cfg["sorter_wrong_whole_packet_probability"]
    echo_error=cfg["net_inverse_and_control_error_in_code_isometry_norm"]
    dp=cfg["central_differential_arm_phase_error_per_unit_momentum"]
    # Only D on the auxiliary-occupied intermediate state incurs central angle error.
    eta=2*math.sin(3*ellmax/2)*math.sqrt(a_wrong)+3*dp+echo_error
    s_floor=2*math.sqrt(2)*old_settings["phase_aligned_joint_real_visibility_floor"]-16*eta
    assert s_floor>2
    beta=math.acos(1/math.sqrt(3))
    max_path=2*(10*math.pi/3-2*beta)+2*ellmax
    return {"sorter":{"beta_radians":round(beta,10),"other_radians":round(math.pi-beta,10),
                      "heavy_spare_probability":round(float(abs(th[1,0])**2),10),
                      "three_light_spare_counts":rounded(abs(tl[:,0])**2),
                      "locked_three_light_spare_counts":rounded(abs(locked[:,0])**2)},
            "material_readout":{"native_CHSH_correlations":rounded(corr_matrix),"S":round(ideal,10),
                                "locked_competitor_including_its_own_zero_axis_S":round(float(competitor),10),
                                "extra_observable_angles_over_pi":[0,cfg["holdout_theta_pi_units"]],
                                "extra_correlation":round(observed,10)},
            "physical_controls_per_setting":{"splitter_or_inverse_count":12,"translation_or_inverse_count":12,
                                             "maximum_total_absolute_dimensionless_translation":round(max_path,10),
                                             "new_phase_beam_inverse_error":round(eta,10),
                                             "S_floor_for_0p9_source_visibility":round(s_floor,10)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    wire=json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        assert result==load("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1902 main", hashlib.sha256(wire.encode()).hexdigest()[:12])
