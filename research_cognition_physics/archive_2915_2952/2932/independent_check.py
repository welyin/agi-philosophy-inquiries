"""Reconstruct the fixed momentum and photon block before computing either held-out ticket."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RING = 400.
UNIT = 2*math.pi/RING
MASS, N, K1, K2, Q = 100., 6, 60, -40, 160
DELTA = (K1-K2)*UNIT
KIN = DELTA**2/(2*MASS)
LIGHT = [10*abs(n)*UNIT for n in [K1, K2]]
GAP = LIGHT[0]-LIGHT[1]-KIN
LAMBDA = .4/math.sqrt(4*3)
PHI, V, T = .04, .3, 2.3
B = LAMBDA*math.sqrt(4*(2+1))


def recoil_space():
    # For each 6-photon occupation, momentum conservation fixes the substrate momentum.
    labels = [(s,n,N-n,Q-K1*n-K2*(N-n)) for s in [0,1] for n in range(N+1)]
    on = np.diag([s*GAP+n*LIGHT[0]+j*LIGHT[1]+(p*UNIT)**2/(2*MASS)
                  for s,n,j,p in labels])
    for index, (s,n,j,p) in enumerate(labels):
        if not s and n:
            dest = labels.index((1,n-1,j+1,p+K1-K2))
            on[index,dest] = on[dest,index] = LAMBDA*math.sqrt(n*(j+1))
    char = np.array([s+n for s,n,_,_ in labels])
    assert np.linalg.norm((char[None,:]-char[:,None])*on)==0
    selected = np.flatnonzero(char == 4)
    exclusion = np.ix_(np.flatnonzero(char != 4), selected)
    assert selected.size == 2 and np.linalg.norm(on[exclusion]) == 0
    block = on[np.ix_(selected,selected)]
    centred = block - block[0,0]*np.eye(2)
    np.testing.assert_allclose(centred, [[0,B],[B,0]], atol=2e-14, rtol=0)
    assert all(p+K1*n+K2*j==Q for s,n,j,p in labels)
    return dict(recoil_modes=[list(labels[i]) for i in selected],
                all_momentum_dimension=len(labels), carrier=float(block[0,0]),
                light_frequencies=LIGHT, recoil_energy=KIN, source_gap=GAP,
                centre_rabi_coefficient=float(block[1,0]), signed_momentum=DELTA,
                centre_flip_probability=math.sin(B)**2)


def inventory_weights():
    old = json.loads((HERE.parent/"2930/inputs.json").read_bytes())
    n = old["central_counts"]
    outer = math.asin(old["synthetic_outer_X"])/(2*old["dt_outer_ramsey"])
    unit = outer/(n[0]+n[1])
    weak = np.zeros(4)
    for position, count in enumerate(n):
        for _ in range(count):
            for edge in (position-1,position):
                if 0 <= edge < 4:
                    weak[edge] += unit
    assert len(n)==5 and sum(n)==old["source_total"]==32
    np.testing.assert_allclose(weak,[1/8,1/4,1/4,1/8],rtol=0,atol=3e-15)
    return weak


def orbital(weak=None,tau=1):
    hor = [1., math.sqrt(1.5), math.sqrt(1.5), 1.]
    h0 = np.zeros((15,15))
    h = np.zeros((30,30), dtype=complex)
    for row in range(3):
        for col in range(5):
            n = 5*row+col
            items = []
            if col<4:
                items.append((n+1, hor[col], row==1))
            if row<2:
                items.append((n+5, V/math.sqrt(2), False))
            for dest, strength, curls in items:
                h0[n,dest] = h0[dest,n] = strength
                for spin in [0,1]:
                    if weak is None:
                        coeff = strength*np.exp(1j*(2*spin-1)*PHI*curls)
                    else:
                        coeff = strength+1j*tau*(2*spin-1)*(weak[col] if curls else 0)
                    h[2*dest+spin,2*n+spin] = coeff
                    h[2*n+spin,2*dest+spin] = coeff.conjugate()
    return h, np.kron(h0, np.eye(2))


def joint_hamiltonians(name,park,weak,tau):
    active, baseline = orbital(weak,tau)
    incident_p = park*UNIT
    detuning = incident_p*DELTA/MASS
    site0 = np.array([[0,B],[B,detuning]])
    active += np.kron(np.eye(15),np.diag([0,detuning]))
    for n in range(15):
        m = n%5-2
        extra = 0
        if name == "compensated":
            extra = -m*DELTA
        if name == "outer_site_mask" and abs(m)==2:
            extra = math.pi/2
        h = B*np.exp(1j*(m*DELTA+extra))
        active[2*n+1,2*n] = h
        active[2*n,2*n+1] = h.conjugate()
    return active,baseline,site0


def readout(name, park=0, weak=None, tau=1):
    active,baseline,site0 = joint_hamiltonians(name,park,weak,tau)
    detuning = site0[1,1]
    src_e, spins = np.linalg.eigh(site0)
    gap = src_e[1]-src_e[0]
    flip = np.kron(np.eye(15),site0)
    e, states = np.linalg.eigh(active)
    initial = np.zeros(30,complex)
    initial[14:16] = spins[:,0]
    final = states@(np.exp(-1j*e*T)*(states.conj().T@initial))
    coherent_pairs = final.reshape(15,2)
    pplus = np.sum(abs(coherent_pairs@spins[:,1])**2)
    bare_sigma_x_after_tracing_photons_and_substrate = 0.
    bare_high = float(np.sum(abs(coherent_pairs)**2,axis=0)@abs(spins[:,1])**2)
    on = np.vdot(initial,(active-baseline-flip)@initial).real
    off = np.vdot(final,(baseline+flip-active)@final).real
    leftover = np.vdot(final,baseline@final).real
    assert abs(on+off-leftover-gap*pplus)<8e-14
    popchange = float(np.sum(abs(coherent_pairs[:,1])**2)-abs(spins[1,0])**2)
    support_energy = popchange*(detuning+KIN)
    photon_energy = popchange*(LIGHT[1]-LIGHT[0])
    source_energy = popchange*GAP
    assert abs(support_energy+photon_energy+source_energy-popchange*detuning)<1e-14
    temperatures = []
    for beta in [.4,1.2]:
        weights = np.exp(-beta*(e-e.min()))
        temperatures.append(float(e@weights/weights.sum()))
    return dict(joint_plus=float(pplus), joint_ticket_energy=float(gap*pplus),
                detuning=detuning, exchange_gap=float(gap),
                support_momentum_change=popchange*DELTA, mode_momentum_change=-popchange*DELTA,
                recoil_kinetic_change=support_energy, light_energy_change=photon_energy,
                bare_source_energy_change=source_energy,
                bare_x_plus=(1+bare_sigma_x_after_tracing_photons_and_substrate)/2,
                bare_high_using_same_source_basis=bare_high,
                on_work=float(on), off_work=float(off), bare_orbital=float(leftover),
                relative_thermal_energies=temperatures,
                heat=temperatures[0]-temperatures[1], moment4=float(sum(e**4)))


def independent_precision():
    # Independent example of a signed momentum, a ruler and centre-site probability.
    dt, dp, da, dres, dpobs = .00001, .0001, .0001, .0001, .00005
    dk = dp + abs(DELTA)*da + dp*da
    raw = math.sin(B)**2
    band = dpobs+dres*(1+dt)/2
    lo = math.asin(math.sqrt(raw-band))/(1+dt)
    hi = math.asin(math.sqrt(raw+band))/(1-dt)
    db = max(abs(lo-B),abs(hi-B))
    eps = db + (B+db)*2*dk + dres/2
    assert db<.0002 and dk<.0012
    return dict(input_dP=dp, ruler_da=da, signed_raman_residual=dres,
                absolute_rabi_probability_error=dpobs, absolute_time_error=dt,
                bound_dk=dk, rabi_interval=[lo,hi], bound_db=db,
                joint_generator_budget_for_these_contributions=eps)


def calculate():
    physical = recoil_space()
    runs = {m:readout(m) for m in ["plane_wave","compensated","outer_site_mask"]}
    prior = json.loads((HERE.parent/"2931/results.json").read_bytes())
    for name, old in zip(["compensated","plane_wave"], prior["layouts"]):
        assert abs(runs[name]["joint_plus"]-old["energy_ticket_probability"])<5e-13
        assert abs(runs[name]["heat"]-old["heat_to_cold_copy"])<5e-13
    moving = {str(q):readout("plane_wave",q) for q in [-640,640]}
    assert abs(moving["640"]["joint_plus"]-moving["-640"]["joint_plus"])<2e-13
    assert abs(moving["640"]["support_momentum_change"]+moving["-640"]["support_momentum_change"])<2e-13
    weak = inventory_weights()
    plus, _ = orbital(weak,1)
    minus, _ = orbital(weak,-1)
    whole = np.zeros((60,60),complex)
    whole[:30,:30] = joint_hamiltonians("plane_wave",0,weak,1)[0]
    whole[30:,30:] = joint_hamiltonians("plane_wave",0,weak,-1)[0]
    tau_z = np.diag(np.r_[np.ones(30),-np.ones(30)])
    assert np.linalg.norm(whole@tau_z-tau_z@whole)==0
    ref = json.loads((HERE.parent/"2930/independent_results.json").read_bytes())
    for frozen in [plus[1::2,1::2], minus[1::2,1::2]]:
        eigenvalues = np.linalg.eigvalsh(frozen)
        assert abs(eigenvalues[2]-eigenvalues[0]-ref["meter"][1]["predicted"]["gap"])<3e-13
    np.testing.assert_allclose(plus[1::2,1::2],minus[1::2,1::2].conj(),rtol=0,atol=0)
    assert all(abs(plus[2*(6+m)+1,2*(5+m)+1].imag-weak[m])<1e-14 for m in range(4))
    rows = {str(q):readout("plane_wave",q,weak,1) for q in [-640,0,640]}
    other_tau = {str(q):readout("plane_wave",q,weak,-1) for q in [-640,0,640]}
    controls = {n:readout(n,0,weak,1) for n in ["compensated","outer_site_mask"]}
    # Each block may be attached to an orthogonal reference state held by a partner.
    seed = np.zeros(60,complex)
    seed[[14,44]] = .5
    seed[[15,45]] = -.5
    e60,v60 = np.linalg.eigh(whole)
    end = (v60@(np.exp(-1j*e60*T)*(v60.conj().T@seed))).reshape(2,15,2)
    ticket = float(np.sum(abs(end.sum(axis=2))**2)/2)
    overlap = 2*np.vdot(end[1],end[0])
    assert abs(ticket-(rows["0"]["joint_plus"]+other_tau["0"]["joint_plus"])/2)<2e-13
    assert 0<abs(overlap)<1-1e-5
    inventory = dict(weak=weak.tolist(), encoded_dimension=60, tau_plus=rows, tau_minus=other_tau,
                     extra_site_phases_at_rest=controls, equal_weight_partner_ticket=ticket,
                     conditional_orbital_source_overlap=[float(overlap.real),float(overlap.imag)])
    return dict(microscopic_sector=physical, uniform_phase_legacy_material=runs,
                uniform_phase_legacy_moving=moving, source_inventory_2930=inventory,
                calibration=independent_precision())


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for i,j in zip(x,y):
            compare(i,j)
    else:
        assert math.isclose(x,y,rel_tol=1e-10,abs_tol=2e-12),(x,y)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = cli.parse_args()
    answer = calculate()
    output = HERE/"independent_results.json"
    if args.write:
        output.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf8")
    else:
        compare(answer,json.loads(output.read_bytes()))
        print("2932 independent finite sector, terminal logical charge, recoil, heat and phase-mask checks passed")
