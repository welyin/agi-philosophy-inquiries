"""Two autonomous spatial Ramsey gates with a finite carried energy reference."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H = np.array([[1,1],[1,-1]])/math.sqrt(2)
READ = np.kron(H,H)
BITS = np.array([[0,0],[0,1],[1,0],[1,1]])


def amplitudes(k, barriers, hop, length):
    k = np.asarray(k)[:,None]
    q = np.arccos(np.cos(k)+barriers[None,:]/(2*hop)+0j)
    sinc_ratio = np.sin(length*q)/np.sin(q)
    denominator = np.cos(length*q) - 1j*(1-np.cos(k)*np.cos(q))*sinc_ratio/np.sin(k)
    trans = np.exp(-1j*k*length)/denominator
    refl = (barriers[None,:]*np.exp(1j*k)*sinc_ratio/(2j*hop*np.sin(k)))/denominator
    assert np.max(abs(abs(trans)**2+abs(refl)**2-1)) < 5e-13
    return trans,refl


def readout(mat, internal_energy):
    success = np.trace(mat).real
    conditional = mat/success
    ports = np.diag(READ@mat@READ.T).real
    pt = conditional.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    return dict(probability=success, joint_ports=ports.tolist(),
                conditional_clock_energy=ports@internal_energy/success,
                conditional_reference_energy=internal_energy[-1]-ports@internal_energy/success,
                relational_negativity=-np.minimum(np.linalg.eigvalsh(pt),0).sum(),
                conditional_purity=np.trace(conditional@conditional).real)


def scattering(cfg, length, frac, points):
    hop = cfg["hop"]
    gaps = cfg["gap_unit"]*np.array(cfg["clock_gap_multiples"])
    energies = BITS@gaps
    barriers = frac*cfg["near_A_increment"]/gaps[0]*energies
    k0 = cfg["carrier_k"]
    u = np.linspace(-1,1,points)
    k = k0+u*cfg["packet_half_width"]
    weights = (1+np.cos(np.pi*u))**2
    weights /= weights.sum()
    t,r = amplitudes(k,barriers,hop,length)
    kinetic = 2*hop*(1-np.cos(k))
    frames = {}
    for name,amp in (("through",t),("returned",r)):
        gram = (amp.T*weights)@amp.conj()
        out = readout(gram/4,energies)
        out["conditional_lead_kinetic"] = np.sum(weights*kinetic*np.mean(abs(amp)**2,axis=1))/out["probability"]
        if name == "through":
            out["transmission_by_prepared_branch"] = np.diag(gram).real.tolist()
            out["mixed_phase"] = np.angle(gram[3,2]*gram[0,1])
            out["conditional_B_fringe_phases_A_0_1"] = [np.angle(gram[1,0]),np.angle(gram[3,2])]
            out["conditional_B_fringe_visibilities_A_0_1"] = [
                2*abs(gram[hi,lo])/(gram[hi,hi].real+gram[lo,lo].real) for lo,hi in ((0,1),(2,3))]
        frames[name] = out
    np.testing.assert_allclose(sum(d["probability"] for d in frames.values()),1)
    np.testing.assert_allclose(sum(d["conditional_lead_kinetic"]*d["probability"] for d in frames.values()),
                               weights@kinetic)
    carrier = amplitudes([k0],barriers,hop,length)[0][0]
    return dict(length=length,field_fraction=frac,blank_weak_time=length/(2*hop*np.sin(k0)),
                mono_mixed_phase=np.angle(carrier[0]*carrier[3]/(carrier[2]*carrier[1])),
                input_lead_kinetic=weights@kinetic,**frames)


def bessel(n,x):
    term = (x/2)**n/math.factorial(n)
    value = term
    for j in range(1,60):
        term *= -(x/2)**2/(j*(n+j))
        value += term
    return value


def real_time(cfg):
    box = cfg["finite_box"]
    hop = cfg["hop"]
    gaps = cfg["gap_unit"]*np.array(cfg["clock_gap_multiples"])
    energies = BITS@gaps
    v = cfg["near_A_increment"]/gaps[0]*energies
    x = np.arange(-box["radius"],box["radius"]+1)
    y = cfg["packet_half_width"]*(x-box["packet_center"])/np.pi
    packet = (np.sinc(y)+(np.sinc(y+1)+np.sinc(y-1))/2)*np.exp(1j*cfg["carrier_k"]*(x-box["packet_center"]))
    mask = x>0
    clipped_fraction = np.vdot(packet[mask],packet[mask]).real/np.vdot(packet,packet).real
    packet[mask] = 0
    packet /= np.linalg.norm(packet)
    psi = np.repeat(packet[:,None]/2,4,axis=1)
    middle = (x>=1)&(x<=box["length"])
    right = x>box["length"]
    left = x<=0
    radius = 2*hop+max(v)/2
    diag = (middle[:,None]*v[None,:]-max(v)/2)/radius
    def scaled(p):
        q = diag*p
        q[1:] -= hop/radius*p[:-1]
        q[:-1] -= hop/radius*p[1:]
        return q
    dt = box["step"]
    order = box["order"]
    z = radius*dt
    coeff = [(2 if n else 1)*(-1j)**n*bessel(n,z) for n in range(order+1)]
    n = order+1
    one_step_bound = 2*(z/2)**n/math.factorial(n)*math.exp(z*z/(4*(n+1)))/(1-z/(2*(n+1)))
    rows = {}
    for step in range(1+round(max(box["observe_times"])/dt)):
        time = step*dt
        if time in box["observe_times"]:
            rp = np.sum(abs(psi[right]@READ.T)**2,axis=0)
            probs = [float(np.linalg.norm(psi[reg])**2) for reg in (left,middle,right)]
            np.testing.assert_allclose(sum(probs),1,atol=1e-11,rtol=0)
            rows[str(int(time))] = dict(marker_00_10_11=probs,far_joint_ports=rp.tolist(),
                                       extra_clock_energy_in_segment=np.sum(abs(psi[middle])**2*v))
        if time == max(box["observe_times"]):
            break
        a = psi
        b = scaled(a)
        new = coeff[0]*a+coeff[1]*b
        for c in coeff[2:]:
            a,b = b,2*scaled(b)-a
            new += c*b
        psi = new
    return dict(initial_positive_x_fraction_before_cut=clipped_fraction,steps=step,
                chebyshev_truncation_bound_all_steps=math.expm1(step*math.log1p(one_step_bound)),times=rows)


def run(cfg):
    points = cfg["points"]
    out = [scattering(cfg,L,1,points) for L in cfg["segment_lengths"]]
    weak = scattering(cfg,cfg["segment_lengths"][-1],cfg["weak_field_fraction"],points)
    fine = scattering(cfg,cfg["segment_lengths"][-1],1,2*points-1)
    np.testing.assert_allclose(out[-1]["through"]["joint_ports"],fine["through"]["joint_ports"],atol=3e-12)
    box = real_time(cfg)
    latest = box["times"][str(max(cfg["finite_box"]["observe_times"]))]
    diff = max(abs(np.array(latest["far_joint_ports"])-out[-1]["through"]["joint_ports"]))
    return dict(finite_packet=out,weak=weak,finite_box=box,late_largest_port_difference=diff)


def compare(now,saved):
    if isinstance(now,dict):
        assert now.keys()==saved.keys()
        for k in now:
            compare(now[k],saved[k])
    elif isinstance(now,list) and now and isinstance(now[0],dict):
        assert len(now)==len(saved)
        for a,b in zip(now,saved):
            compare(a,b)
    else:
        np.testing.assert_allclose(now,saved,atol=3e-10,rtol=3e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = run(json.loads((HERE/"inputs.json").read_bytes()))
    path = HERE/"results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3612 OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
