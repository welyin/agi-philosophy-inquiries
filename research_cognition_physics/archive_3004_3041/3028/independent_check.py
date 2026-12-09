"""A finite coherent comparison for the three-level moving support in round 3028."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def pulse(H, tau):
    e,u=np.linalg.eigh(H)
    return (u*np.exp(-1j*tau*e))@u.conj().T


def read_choi(U):
    # Reference |Phi>, active (U x 1)|Phi> and the normalized full path state.
    ent=np.eye(3).reshape(-1)/math.sqrt(3)
    active=np.kron(U,np.eye(3))@ent
    branches=np.concatenate((ent,active))/math.sqrt(2)
    state=np.outer(branches,branches.conj())
    return (2*math.sqrt(3)*state[9:,:9]@ent).reshape(3,3)


def run():
    c=json.loads((HERE/"inputs.json").read_bytes())
    e=np.array(c["base_levels"])
    en=np.array(c["gate_levels"])
    w=np.array([-np.prod(ei-en)/(c["gate_dose"]*np.prod(ei-np.delete(e,i)))
                for i,ei in enumerate(e)])
    nominal=c["registered_slope"]*np.sqrt(np.outer(w,w))+c["common_force_offset"]*np.eye(3)
    old=json.loads((HERE/"results.json").read_bytes())
    tau=.4
    energy_radius=1.4
    e_ref=(e[0]+e[-1])/2
    H0=np.diag(e)-e_ref*np.eye(3)
    nodes=np.linspace(-c["bounded_stroke"],c["bounded_stroke"],17)
    step=float(nodes[1]-nodes[0])
    curvature=4.
    times=old["selected_time"]
    obs_epsilon=2e-6
    arm_error=1e-6
    max_U_error=3*math.sqrt(2)*obs_epsilon+2*arm_error
    disk_radius=2*math.sin(tau*energy_radius/2)
    assert tau*energy_radius<math.pi/3 and disk_radius<1
    delta_H=max_U_error/(tau*(1-disk_radius))+c["spectral_total_energy_halfwidth"]
    delta_uniform=delta_H+curvature*step**2/8
    delta_derivative=delta_H/step+curvature*step/2
    size=abs(nominal[0,2])
    bounds=[size-delta_derivative,size+delta_derivative]
    total_error=delta_uniform*times+old["cutoffs"][-1]["state_projection_bound"]
    curve_strength=size/(e[2]-e[0])
    def rotate(z):
        v=curve_strength*z
        return np.array([[math.cos(v),0,-math.sin(v)],[0,1,0],[math.sin(v),0,math.cos(v)]])
    def rotating(z):
        v=rotate(z)
        return v@(H0+z*nominal)@v.T
    checked=[]
    for z in nodes:
        H=H0+z*nominal
        U=pulse(H,tau)
        np.testing.assert_allclose(read_choi(U),U,atol=1e-14)
        alt=rotating(z)
        np.testing.assert_allclose(np.linalg.eigvalsh(H),np.linalg.eigvalsh(alt),atol=1e-14)
        diff=read_choi(pulse(alt,tau))-U
        checked.append(np.max([abs(diff.real),abs(diff.imag)]))
    np.testing.assert_allclose((rotating(1e-6)-rotating(-1e-6))[0,2]/2e-6,0,atol=1e-9)
    assert min(bounds)>0 and total_error<.02 and checked[-1]>100*max_U_error
    rot_curvature=4*curve_strength*np.linalg.norm(nominal,2)+4*curve_strength**2*energy_radius
    assert rot_curvature<curvature
    fast_frequency=2*math.pi/step
    adm_amplitude=curvature/fast_frequency**2
    blind_amplitude=size/fast_frequency
    for z in nodes:
        assert abs(math.sin(fast_frequency*z))<1e-12
    scalar_twist_phase=tau*.2*float(nodes[-1])
    return dict(registered_compare_time=tau, reference_energy=e_ref, energy_norm_cap=energy_radius,
                grid_step=step, phase_anchored_unitary_error=max_U_error, generator_node_bound=delta_H,
                global_generator_error=delta_uniform, finite_stroke_derivative_error=delta_derivative,
                lower_upper_force_magnitude=bounds, force_line_weight=np.square(bounds).tolist(),
                autonomous_probability_total_bound=total_error,
                autonomous_new_probability_intervals={
                    name:[old["cutoffs"][-1][name]-total_error,old["cutoffs"][-1][name]+total_error]
                    for name in ("original_pair","new_upper")},
                rotating_candidate_real_or_imag_residual_at_positive_end=float(checked[-1]),
                rotating_model_curvature_cap=rot_curvature,
                partner_test_failure_cap_each_transport=arm_error**2/6,
                honest_ripple_slope=adm_amplitude*fast_frequency,
                unrestricted_counterexample_max_energy=blind_amplitude,
                unrestricted_counterexample_curvature=size*fast_frequency,
                missing_scalar_phase=scalar_twist_phase,
                shots_sufficient_per_quadrature=math.ceil(6*math.log(2*17*18/.01)/obs_epsilon**2))


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    opt=ap.add_mutually_exclusive_group(required=True)
    opt.add_argument("--check",action="store_true")
    opt.add_argument("--write",action="store_true")
    args=ap.parse_args()
    ans=run()
    outfile=HERE/"independent_results.json"
    if args.write:
        with outfile.open("x",encoding="utf8") as f:
            json.dump(ans,f,allow_nan=False,indent=2)
            f.write("\n")
    else:
        check(ans,json.loads(outfile.read_bytes()))
        print("3028 independent: phase-anchored finite-stroke test and autonomous error bound verified")
