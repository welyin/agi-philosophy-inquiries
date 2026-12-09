"""Project a momentum-conserving two-mode exchange into its exact finite sector."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(15)
M=np.tile(np.arange(-2,3),3)


def orbital(v,flux,source_edges=None):
    a=np.zeros((15,15),complex)
    for j,m in enumerate(M):
        row=j//5
        if m<2:
            hopping=math.sqrt(6-m*(m+1))/2
            a[j+1,j]=hopping*np.exp(1j*flux*(row==1))
            if row==1 and source_edges is not None:
                a[j+1,j]=hopping+1j*source_edges[m+2]
        if row<2:
            a[j+5,j]=v/math.sqrt(2)
    return a+a.T.conj()


def receipt(p, q, kappa, b, delta, prev, source_edges=None):
    v,phi=prev["vertical_coupling"],prev["conditional_middle_row_phase"]
    h=orbital(v,phi,source_edges)
    flip=b*np.diag(np.exp(1j*M*kappa))
    total=np.block([[h+delta/2*I,flip],[flip.T.conj(),h.conj()-delta/2*I]])
    uniform=np.array([[delta/2,b],[b,-delta/2]])
    values, basis=np.linalg.eigh(uniform)
    low,high=basis[:,0],basis[:,1]
    gap=values[1]-values[0]
    start=np.kron(low,I[:,7])
    levels, states=np.linalg.eigh(total)
    wave=states@(np.exp(-1j*prev["proper_exposure"]*levels)*(states.T.conj()@start))
    spin=wave.reshape(2,15)
    probability=float(np.linalg.norm(high@spin)**2)
    bare_plus=float(np.linalg.norm(spin[0])**2)
    orbit=orbital(v,0)
    orbit_energy=float(np.vdot(wave,np.kron(np.eye(2),orbit)@wave).real)
    heat=[]
    for beta in prev["hot_cold_inverse_temperatures"]:
        weights=np.exp(-beta*(levels-levels.min()))
        heat.append(float(np.dot(weights,levels)/weights.sum()))
    return {"initial_support_momentum_minus_branch":p,"kick":q,"relative_gradient":kappa,
            "detuning":delta,"uniform_source_energy_receipt_gap":gap,
            "joint_excitation_probability":probability,"receiver_mean_energy":gap*probability,
            "full_on_to_off_mean_work":orbit_energy+gap*probability,
            "bare_spin_up_probability":bare_plus,"mean_support_momentum_after":p+q*bare_plus,
            "sector_isochoric_energy":heat[0]-heat[1]}


def evaluate(cfg):
    prev=json.loads((HERE/cfg["previous_source"]).read_bytes())
    material=json.loads((HERE/cfg["original_material"]).read_bytes())
    old=json.loads((HERE/cfg["original_receipts"]).read_bytes())
    counts=np.array(material["central_counts"])
    assert counts.sum()==material["source_total"]
    source_edges=(old["source_g"]*old["rate_in_hopping_units"]*
                  (counts[:-1]+counts[1:])/(2*counts.sum()))
    assert np.allclose(source_edges,old["forward_source_imaginary"])
    pstep=2*math.pi*cfg["hbar"]/cfg["length"]
    k1,k2=cfg["positive_beam_mode"],cfg["negative_beam_mode"]
    q=(k1-k2)*pstep
    mass=cfg["support_mass"]
    w1,w2=cfg["common_mode_speed"]*pstep*np.abs([k1,k2])
    epsilon=w1-w2-q*q/(2*mass)
    n1,n2=cfg["photons_in_incident"]
    b=cfg["origin_resonant_half_gap"]
    single=b/math.sqrt(n1*(n2+1))
    settings=[]
    source_material_settings=[]
    for handed in (1,-1):
        kick=handed*q
        kappa=kick*cfg["spacing"]/cfg["hbar"]
        for n in cfg["parked_support_modes"]:
            p=pstep*n
            # Compare the two physical product states before diagonalising.
            minus=p*p/(2*mass)+n1*w1+n2*w2
            plus=(p+kick)**2/(2*mass)+(n1-1)*w1+(n2+1)*w2+epsilon
            delta=plus-minus
            assert abs(delta-p*kick/mass)<2e-13
            pin=p+handed*(n1*k1+n2*k2)*pstep
            pout=p+kick+handed*((n1-1)*k1+(n2+1)*k2)*pstep
            assert abs(pin-pout)<2e-13
            settings.append(receipt(p,kick,kappa,single*math.sqrt(n1*(n2+1)),delta,prev))
            source_material_settings.append(receipt(p,kick,kappa,b,delta,prev,source_edges))
    dk=(cfg["spacing"]*cfg["momentum_transfer_error"]+abs(q)*cfg["spacing_error"]
        +cfg["momentum_transfer_error"]*cfg["spacing_error"])/cfg["hbar"]
    db=cfg["origin_half_gap_error"]
    herror=(cfg["rest_hamiltonian_error"]+cfg["net_differential_detuning_error"]/2+db
            +(b+db)*2*dk)
    sample=math.sqrt(math.log(2*(len(settings)+len(source_material_settings))/cfg["family_sampling_failure"]) /
                     (2*cfg["all_launches_per_setting"]))
    ticket=(2*prev["proper_exposure"]*herror+2*3.2*cfg["clock_time_error"]
            +cfg["prepared_state_trace_error"]+cfg["terminal_effect_error"]+sample)
    # A local phase opposing the relative propagation leaves the total kick exact.
    flat=receipt(0,q,0,b,0,prev)
    assert abs(settings[0]["joint_excitation_probability"]-flat["joint_excitation_probability"])>2*ticket
    assert abs(settings[0]["joint_excitation_probability"]-settings[3]["joint_excitation_probability"])<2*ticket
    return {"mode_energies":[w1,w2],"bare_source_gap":epsilon,"single_photon_coupling":single,
            "sector_dimension":30,"settings":settings,"compensated_relative_phase_control":flat,
            "original_32_source_material_settings":source_material_settings,
            "original_center_bond_imaginary_parts":source_edges.tolist(),
            "kappa_halfwidth":dk,"joint_probability_halfwidth":ticket,
            "halfwidth_uniform_gap":2*db+cfg["net_differential_detuning_error"],
            "origin_light_to_support_recoil_energy":q*q/(2*mass)}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items(): same(v,b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): same(x,y)
    else: assert np.isclose(a,b,rtol=2e-10,atol=2e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    output=evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    else:
        same(output,json.loads(path.read_bytes()))
        print("2932: number-momentum sectors, Doppler response and physical ports verified.")
