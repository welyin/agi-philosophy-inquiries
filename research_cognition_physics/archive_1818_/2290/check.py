"""Check the same receiver and the same trimer with explicit 27-, 36- and 54-state Hamiltonians."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def close(x,y):
    np.testing.assert_allclose(x,y,atol=3e-10,rtol=0)


def real(value):
    return round(float(np.real(value)),10)+0.


def swap(i,j):
    return np.eye(27).reshape(3,3,3,27).swapaxes(i,j).reshape(27,27)


def evolve(hamiltonian,time):
    energy,axes=np.linalg.eigh(hamiltonian)
    return (axes*np.exp(-1j*time*energy))@axes.conj().T


def measure(projector,state):
    return np.trace(projector@state).real


def thermal_high(beta,gap):
    return 1/(1+math.exp(beta*gap))


def switch_trial(bare,coupling,initial,target,time):
    u=evolve(bare+coupling,time)
    final=u@initial@u.conj().T
    change=np.trace(bare@(final-initial)).real
    close(change,-np.trace(coupling@(final-initial)).real)
    close(np.trace(final),1)
    return {"target":real(measure(target,final)),"switch_work":real(change)}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old_input=json.loads((HERE/cfg["charge_input"]).read_text(encoding="utf8"))
    old_results=json.loads((HERE/cfg["charge_output"]).read_text(encoding="utf8"))
    source_rate=float(Fraction(old_results["same_root_readiness_fraction"]))
    psi=runpy.run_path(str(HERE/cfg["seed_state"]))["singlet"]().reshape(-1)
    eps=np.outer(psi,psi.conj())
    ident=np.eye(27)
    a,b,c=cfg["exchange_J12_J23_J31"]
    total,split=a+b+c,math.sqrt(a*a+b*b+c*c-a*b-b*c-c*a)
    p12,p23,p31=swap(0,1),swap(1,2),swap(2,0)
    h=a*p12+b*p23+c*p31
    energies,axes=np.linalg.eigh(h)
    spectrum=[-total,-split,split,total]
    projectors=[]
    for value,dimension in zip(spectrum,[1,8,8,10],strict=True):
        sub=axes[:,np.isclose(energies,value,atol=1e-11,rtol=0)]
        assert sub.shape[1]==dimension
        projectors.append(sub@sub.conj().T)
    close(projectors[0],eps)
    close(sum(projectors),ident)
    for s in (p12,p23,p31):
        close(s@eps,eps@s)
    beta=cfg["beta_J0"]
    probs=np.array([1,8,8,10])*np.exp(-beta*(np.array(spectrum)+total))
    probs/=sum(probs)
    embed=np.sqrt(3)*psi.reshape(9,3)
    vertex=np.kron(embed.conj().T,np.eye(3))
    anti=(ident-p12)/2
    close(vertex.conj().T@vertex,anti)
    close(vertex@vertex.conj().T,np.eye(9))
    local_eigen=old_input["models"]["one_whole_carrier"]
    charge=np.kron(np.eye(9),np.diag(local_eigen))
    q=np.diag(local_eigen)
    total_charge=np.kron(q,np.eye(9))+np.kron(np.eye(3),np.kron(q,np.eye(3)))+charge
    output_charge=np.kron(-q.T,np.eye(3))+np.kron(np.eye(3),q)+sum(local_eigen)*np.eye(9)
    close(vertex@total_charge,output_charge@vertex)
    close(h@total_charge,total_charge@h)
    variance=float(np.var(local_eigen))
    close(variance,old_results["models"]["one_whole_carrier"]["charge_variance"])
    close(variance,np.vdot(psi,charge@charge@psi)-np.vdot(psi,charge@psi)**2)
    close(anti@charge@psi,charge@psi)
    clock_angle=cfg["fusion_angle_over_pi"]*math.pi
    coupling=cfg["fusion_switch_coupling_over_J0"]
    time=clock_angle/coupling
    thermal_coupling=coupling/math.sqrt(variance)
    offset=cfg["net_free_dual_sector_energy_J0"]
    high,low=np.diag([0,1]),np.diag([1,0])
    x=np.array([[0.,1.],[1.,0.]])
    # Use the actual ordered pre-filter product, followed by one neutral thermal coin.
    raw=np.eye(27)[:,5]  # |012> in base 3
    close(np.abs(raw@psi)**2,1/6)
    rho0=np.outer(raw,raw)
    hot_mix=thermal_high(beta,2*split)
    coin=np.diag([1-hot_mix,hot_mix])
    off=projectors[2]@p12@projectors[1]
    mix_element=math.sqrt(1-((-a+(b+c)/2)/split)**2)
    close(off.conj().T@off,mix_element**2*projectors[1])
    mixing=np.kron(off,np.array([[0,1],[0,0]]))
    mixing=mixing+mixing.conj().T
    bare_mix=np.kron(h,np.eye(2))+np.kron(ident,2*split*high)
    close(bare_mix@mixing,mixing@bare_mix)
    m_u=evolve(mixing,math.pi/(2*mix_element))
    final_mix=m_u@np.kron(rho0,coin)@m_u.conj().T
    rho=np.trace(final_mix.reshape(27,2,27,2),axis1=1,axis2=3)
    mixed_p=[measure(proj,rho) for proj in projectors]
    close(mixed_p,[1/6,(2/3)*(1-hot_mix),(2/3)*hot_mix,1/6])
    # This local exchange cannot change the total occupations or generate a 27-state Gibbs state.
    sector_masks=[np.diag(np.isclose(np.diag(total_charge),1).astype(float)),
                  np.diag([float(len(set(np.unravel_index(i,(3,3,3))))==3) for i in range(27)])]
    restricted=[]
    for mask in sector_masks:
        close(measure(mask,rho),1)
        dims=[int(round(measure(mask,proj))) for proj in projectors]
        pp=np.array(dims)*np.exp(-beta*(np.array(spectrum)+total))
        restricted.append({"multiplicities":dims,"Gibbs_if_supplied":[real(xi) for xi in pp/sum(pp)]})
    # Even the change in the preparation coin has a finite energy account.
    coin_after=np.trace(final_mix.reshape(27,2,27,2),axis1=0,axis2=2)
    coin_heat=2*split*(measure(high,coin_after)-hot_mix)
    close(coin_heat,-np.trace(h@(rho-rho0)).real)
    fusion_interaction=np.zeros((36,36))
    fusion_interaction[27:,:27]=coupling*vertex
    fusion_interaction[:27,27:]=coupling*vertex.conj().T
    fused=np.zeros((36,36));fused[27:,27:]=np.eye(9)
    source=np.zeros((36,36),dtype=complex);source[:27,:27]=rho
    branches={}
    for i,label,sign in ((1,"lower",-1),(2,"upper",1)):
        e=spectrum[i]
        proj=projectors[i]
        w=(1+sign*(-a+(b+c)/2)/split)/2
        close(proj@anti@proj,w*proj)
        close(np.vdot(psi,charge@proj@charge@psi),variance*w)
        gap=e+total
        price=offset-e
        chance=math.sin(clock_angle*math.sqrt(w))**2
        hq=np.kron(h,np.eye(2))+np.kron(ident,gap*high)
        local=switch_trial(hq, thermal_coupling*np.kron(charge,x),
                           np.kron(eps,high),np.kron(proj,low),time)
        hf=np.zeros((36,36));hf[:27,:27]=h+price*ident
        hf[27:,27:]=offset*np.eye(9)
        fusion=switch_trial(hf,fusion_interaction,source,fused,time)
        # For the ideal energy-resolved model, one normalized bright state in the
        # selected octet exchanges with the singlet. The seven orthogonal directions are dark.
        bright=proj@charge@psi/math.sqrt(variance*w)
        close(psi.conj()@charge@bright,math.sqrt(variance*w))
        close(bright.conj()@bright,1)
        hiq,hif=thermal_high(beta,gap),thermal_high(beta,price)
        branches[label]={"initial_energy":real(e),"epsilon_to_octet_gap":real(gap),
                         "fusion_energy_price":real(price),"overlap_with_pair_antisymmetric":real(w),
                         "local_weak_squared_element":real(variance*w),
                         "local_ideal_given_singlet_and_high":real(chance),
                         "fusion_ideal_given_high_ordered_source_unfiltered":real(mixed_p[i]*chance),
                         "fusion_ideal_given_high_if_full_Gibbs_supplied":real(probs[i]*chance),
                         "local_coin_high":real(hiq),"fusion_coin_high":real(hif),
                         "local_all_root_independent_sameT_coin":real(source_rate*hiq*chance),
                         "fusion_all_root_independent_sameT_coin":real(6*source_rate*hif*mixed_p[i]*chance),
                         "reverse_from_unresolved_octet_given_empty_coin":real(chance/8),
                         "local_full_switch":local,"fusion_full_switch":fusion}
    lo,hi=branches["lower"],branches["upper"]
    cross=lambda lf,hf,ll,hl:(lf/hf)/(ll/hl)
    finite=cross(lo["fusion_full_switch"]["target"],hi["fusion_full_switch"]["target"],
                 lo["local_full_switch"]["target"],hi["local_full_switch"]["target"])
    ideal=math.exp(2*beta*split)
    published_cross=cross(lo["fusion_ideal_given_high_ordered_source_unfiltered"],
                          hi["fusion_ideal_given_high_ordered_source_unfiltered"],
                          lo["local_ideal_given_singlet_and_high"],
                          hi["local_ideal_given_singlet_and_high"])
    assert math.isclose(published_cross,ideal,rel_tol=2e-8)
    ready=abs(psi.reshape(3,3,3)[0,1,2])**2
    close(ready,1/6)
    return {"round":2290,"energy_and_Gibbs_populations":[[real(e),real(p)] for e,p in zip(spectrum,probs)],
            "fixed_charge_and_fixed_three_occupations":restricted,
            "ordered_source_after_one_neutral_coin":{"populations":[real(z) for z in mixed_p],
                "mixing_swap_matrix_element":real(mix_element),"incoming_coin_high":real(hot_mix),
                "outgoing_coin_high":real(measure(high,coin_after)),"coin_energy_gain":real(coin_heat)},
            "branches":branches,"ideal_normalized_rate_double_ratio":real(ideal),
            "unfiltered_finite_switch_double_ratio":real(finite),
            "switch_time_in_hbar_per_J0":real(time),
            "singlet_fusion_price":real(offset+total),
            "singlet_probability_preserved_by_swap_only_from_012":real(ready),
            "singlet_probability_preserved_by_swap_only_from_mixed":real(1/27),
            "source_pure_herald_fraction":old_results["same_root_readiness_fraction"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if check:
        if result!=path.read_bytes():
            raise SystemExit("Exchange and fusion results differ")
    else:
        path.write_bytes(result)
    print("2290",hashlib.sha256(result).hexdigest()[:12])
