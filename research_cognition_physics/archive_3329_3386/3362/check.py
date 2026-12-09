"""Source work, package-resolved clock lines and an actual four-state preparation."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE=Path(__file__).resolve().parent
WEIGHTS=np.array([[0,0,0,0],*np.eye(4),[1,1,0,0],[1,0,1,0],[1,0,0,1]])
COUNT=np.array([[6,3,3,3,3,0,0,0],[8,1,1,1,1,2,2,2]])
LEFT_A=np.array([1,0,1,0.])
LEFT_B=np.array([0,1,1,0.])
TAG=LEFT_A-LEFT_B


def package(cfg,angle,direction):
    charge=WEIGHTS@np.array(direction)
    return (2*cfg["ring_hopping"]*COUNT@(1-np.cos(angle*charge/4)),
            cfg["ring_hopping"]/2*COUNT@(charge*np.sin(angle*charge/4)))


def bare(cfg):
    matrix=np.diag([0.,0.,cfg["crowding_cost"],cfg["crowding_cost"]])
    matrix[:2,2:]=-cfg["package_hopping"]
    matrix[2:,:2]=-cfg["package_hopping"]
    return matrix


def diagonal(left,right):
    return np.array([left[0]+right[1],left[1]+right[0],sum(left),sum(right)])


def evaluate_sources(cfg,hl,hr,dl,dr):
    left,sl=package(cfg,hl,dl)
    right,sr=package(cfg,hr,dr)
    matrix=bare(cfg)+np.diag(diagonal(left,right))
    energy,states=np.linalg.eigh(matrix)
    pops=(states[:,:2]**2).T
    delta=(left[0]-left[1]-right[0]+right[1])/2
    chi=np.mean(left)-np.mean(right)
    common=np.mean(left)+np.mean(right)
    u=cfg["crowding_cost"]
    v=cfg["package_hopping"]
    for val in energy-common:
        poly=(val**2-delta**2)*((val-u)**2-chi**2)-4*v**2*val*(val-u)
        assert abs(poly)<2e-9
    zero=np.zeros(2)
    forces=np.column_stack([pops@diagonal(sl,zero),pops@diagonal(zero,sr)])
    if abs(delta)<1e-12:
        true_gap=energy[1]-energy[0]
        assert abs(true_gap*(u+true_gap-chi)*(u+true_gap+chi)-4*v*v*(u+true_gap))<2e-11
        np.testing.assert_allclose(pops[1],[.5,.5,0,0],atol=1e-12)
    return {
        "h_L_R":[hl,hr],"mean_package_E_L_R":[np.mean(left),np.mean(right)],
        "separated_bias_delta":delta,"crowded_bias_chi":chi,"energies":energy.tolist(),
        "clock_gap":energy[1]-energy[0],"configuration_probabilities_0_1":pops.tolist(),
        "left_total_load_0_1":(pops@(LEFT_A+LEFT_B)).tolist(),
        "left_A_minus_B_0_1":(pops@TAG).tolist(),
        "tagged_position_transition_strength":(states[:,0]@(TAG*states[:,1]))**2,
        "holding_torques_L_R_states_0_1":forces.tolist(),
        "next_level_above_clock":energy[2]-energy[1],
    }


def midpoint_grid(length,steps):
    return (np.arange(steps)+.5)*length/steps


def source_drive(cfg,time,amplitudes,dir_left,dir_right,state):
    count=len(amplitudes)
    parts=[]
    for aL,aR in amplitudes:
        left,_=package(cfg,aL,dir_left)
        right,_=package(cfg,aR,dir_right)
        parts.append(diagonal(left,right))
    matrices=bare(cfg)+np.eye(4)[None,:,:]*np.array(parts)[:,None,:]
    energy,basis=np.linalg.eigh(matrices)
    propagators=(basis*np.exp(-1j*energy*time/count)[:,None,:])@basis.transpose(0,2,1)
    previous=None
    work=0.
    for matrix,step in zip(matrices,propagators):
        if previous is not None:
            work+=np.vdot(state,(matrix-previous)@state).real
        state=step@state
        previous=matrix
    assert abs(np.vdot(state,state)-1)<1e-10
    return state,work,matrices[0],matrices[-1]


def physical_pulse(cfg,crossing):
    simple=cfg["simple_root"]
    full=cfg["four_color_direction"]
    h=math.pi*cfg["four_color_angle_over_pi"]
    energies,vec=np.linalg.eigh(bare(cfg))
    state=vec[:,0].astype(complex)
    common,_=package(cfg,h,full)
    pulse_origin=bare(cfg)+sum(common)*np.eye(4)
    _,derivative=package(cfg,h,full)
    signed_port=diagonal(derivative,-derivative)
    dipole=abs(vec[:,1]@(signed_port*vec[:,0]))
    gap=energies[1]-energies[0]
    duration=2*math.pi*cfg["pulse_carrier_cycles"]/gap
    amplitude=math.pi/(dipole*duration)
    times=midpoint_grid(duration,cfg["pulse_intervals"])
    drive=amplitude*np.sin(np.pi*times/duration)**2*np.cos(gap*times)
    pulse_pairs=np.column_stack([h+drive,h-drive])
    packet,work,first,last=source_drive(cfg,duration,pulse_pairs,full,full,state)
    work+=np.vdot(state,(first-pulse_origin)@state).real
    work+=np.vdot(packet,(pulse_origin-last)@packet).real
    assert abs(work-(np.vdot(packet,pulse_origin@packet).real-energies[0]-sum(common)))<2e-9
    # Moving both sources together to zero contributes exactly -sum(common) to work.
    n=cfg["ramp_intervals"]
    u=midpoint_grid(1,n)
    fields=4*np.arccos(1-cfg["crowding_cost"]*(3*u*u-2*u**3)/(12*cfg["ring_hopping"]))
    ramp_pairs=np.column_stack([fields,np.zeros(n)])
    final,rampwork,first,last=source_drive(cfg,cfg["ramp_duration"],ramp_pairs,simple,simple,packet)
    left,_=package(cfg,crossing,simple)
    final_h=bare(cfg)+np.diag(diagonal(left,np.zeros(2)))
    rampwork+=np.vdot(packet,(first-bare(cfg))@packet).real
    rampwork+=np.vdot(final,(final_h-last)@final).real
    ef,vf=np.linalg.eigh(final_h)
    coeff=vf.T@final
    amplitudes=[]
    # At root bias only ground/even-bright levels have a position matrix element to odd level 1.
    for j in [0,2,3]:
        amplitudes.append(2*abs(coeff[1]*coeff[j]*(vf[:,1]@(TAG*vf[:,j]))))
    total=work+rampwork  # common source preparation and removal cancel, starting from both sources zero
    assert abs(total-(np.vdot(final,final_h@final).real-energies[0]))<2e-9
    return {
        "low_dipole_of_four_color_differential_torque":dipole,"actual_full_source_duration":duration,
        "pulse_angular_amplitude":amplitude,"pulse_work":work,
        "after_pulse_level_probabilities":(abs(vec.T@packet)**2).tolist(),
        "common_source_write_then_erase_work":[sum(common),-sum(common)],
        "root_ramp_work":rampwork,"total_work_from_zero_source":total,
        "after_ramp_level_probabilities":(abs(coeff)**2).tolist(),
        "tagged_clock_spectral_amplitudes_ground_then_two_high":amplitudes,
    }


def run(cfg):
    root=cfg["simple_root"]
    full=cfg["four_color_direction"]
    t=cfg["ring_hopping"]
    u=cfg["crowding_cost"]
    crossing=4*math.acos(1-u/(12*t))
    rows=[evaluate_sources(cfg,math.pi*l,math.pi*r,root,root) for l,r in cfg["root_pairs_over_pi"]]
    for i in [0,1]:
        assert abs(rows[i]["clock_gap"]-.1)<1e-12
    match=[]
    for direction,angle in [(cfg["spectator_direction"],math.pi*cfg["spectator_angle_over_pi"]),
                            (full,math.pi*cfg["four_color_angle_over_pi"])]:
        left,_=package(cfg,angle,direction)
        hr=4*math.acos(1-np.mean(left)/(12*t))
        record=evaluate_sources(cfg,angle,hr,direction,root)
        exact=16*t*np.prod(np.sin(angle*np.array(direction)/8))
        assert abs(record["separated_bias_delta"]-exact)<1e-12
        assert abs(record["crowded_bias_chi"])<1e-12
        np.testing.assert_allclose(record["left_total_load_0_1"],1,atol=1e-12)
        match.append(record)
    source_at_crossing,_=package(cfg,crossing,root)
    crowd_diag=np.diag([0.,0.,1.,1.])
    alt=bare(cfg)+np.diag(diagonal(source_at_crossing,np.zeros(2)))+u/50*crowd_diag
    alt_energy=np.linalg.eigvalsh(alt)
    gap0=rows[0]["clock_gap"]
    crowd0=sum(rows[0]["configuration_probabilities_0_1"][0][2:])
    recovered_u=gap0*(1-2*crowd0)/crowd0
    recovered_v=gap0/2*math.sqrt((1-crowd0)/crowd0)
    np.testing.assert_allclose([recovered_u,recovered_v],[u,cfg["package_hopping"]])
    return {"zero_bias_G_and_crowded_fraction":[gap0,crowd0],
            "reconstructed_U_and_v":[recovered_u,recovered_v],
            "positive_contact_alternative_clock_gap_at_crossing":alt_energy[1]-alt_energy[0],
            "root_scan":rows,"crowding_crossing":evaluate_sources(cfg,crossing,0,root,root),
            "equal_mean_but_changed_direction_spectator_then_four_colors":match,
            "finite_clock_preparation_and_delivery":physical_pulse(cfg,crossing)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):
            compare(v,w)
    else:
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=3e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    out=BASE/"results.json"
    if args.check:
        compare(result,json.loads(out.read_text(encoding="utf8")))
        print("3362 shuttle clock, conditional loads, physical drive and work verified")
    else:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
