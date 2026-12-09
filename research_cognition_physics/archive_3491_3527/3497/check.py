"""Finite charged relays: a projected current with exact summation of flat ports."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT/"inputs.json").read_text("utf-8"))
I2 = np.eye(2)
I4 = np.eye(4)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
SPIN = (X, Y, Z)
ALPHA = np.array([np.kron(X, s) for s in SPIN])
BETA = np.kron(Z, I2)
AXES = "xyz"


def adj(a):
    return a.swapaxes(-1, -2).conj()


def theta_kron(a):
    """Duplicate a spin matrix on the two tau port pairs."""
    b = np.zeros((len(a), 4, 4), complex)
    b[:, :2, :2] = b[:, 2:, 2:] = a
    return b


def readout(gap, strength, mass, detuning):
    sigma = P["pulse_sigma_time"]
    def work(offset):
        carrier = detuning + offset
        fourier = np.sqrt(np.pi/2)*sigma*(np.exp(-0.5*(sigma*(gap-carrier))**2)
                                          + np.exp(-0.5*(sigma*(gap+carrier))**2))
        return np.sum(gap*strength*fourier**2)
    return np.array([np.sum(2*strength/gap**3),
                     np.sum(2*strength/(gap*(gap**2-mass**2))),
                     work(P["pulse_carrier_above_detuning"]), np.sum(2*strength/gap),
                     work(P["second_pulse_above_detuning"])])


def projected(k, mass, detuning, j, w, lengths, axes, overlaps):
    sn, cs = np.sin(k), np.cos(k)
    v = np.sqrt(detuning*((1-cs)@w))
    h = np.zeros((len(k), 8, 8), complex)
    h[:, :4, :4] = mass*BETA + np.einsum("bi,ijk->bjk", sn*j, ALPHA)
    h[:, 4:, 4:] = -detuning*BETA
    h[:, :4, 4:] = h[:, 4:, :4] = v[:, None, None]*I4
    e, vec = np.linalg.eigh(h)
    occ, emp = vec[:, :, :4], vec[:, :, 4:]
    delta = e[:, None, 4:] - e[:, :4, None]
    # Occupied / empty stationary dark relays connect only through active ports.
    to_empty = np.sum(abs(emp[:, :2])**2, axis=1)
    from_occ = np.sum(abs(occ[:, 2:4])**2, axis=1)
    dark_gap = np.concatenate([detuning+e[:, 4:], detuning-e[:, :4]], axis=1)
    weights = np.concatenate([to_empty, from_occ], axis=1)
    results = {}
    for i in axes:
        arm = np.zeros((len(k), 2, 2), complex)
        for l in range(3):
            if l != i:
                arm += (np.sqrt(w[l]*w[i])*sn[:, l])[:, None, None]*(SPIN[l]@SPIN[i])
        for eta in overlaps:
            factor = (detuning/(2*v))[:, None, None]
            g1 = factor*(w[i]*sn[:, i, None, None]*I2 + eta*cs[:, i, None, None]*arm)
            g2 = factor*(w[i]*(cs[:, i, None, None]-1)*I2 - eta*sn[:, i, None, None]*arm)
            dark_norm = detuning*w[i]/2 - np.sum(abs(g1[:, :, 0])**2, axis=1)
            assert np.min(dark_norm) > -1e-10
            current = np.zeros_like(h)
            current[:, :4, :4] = (j[i]*cs[:, i, None, None])*ALPHA[i]
            current[:, 4:, :4] = theta_kron(g1)
            current[:, :4, 4:] = adj(current[:, 4:, :4])
            strength = abs(adj(occ)@current@emp)**2
            bright_read = readout(delta, strength, mass, detuning)
            dark_read = readout(dark_gap, weights*dark_norm[:, None], mass, detuning)
            contact = np.zeros_like(h)
            contact[:, :4, :4] = -(j[i]*sn[:, i, None, None])*ALPHA[i]
            contact[:, 4:, :4] = theta_kron(g2)
            contact[:, :4, 4:] = adj(contact[:, 4:, :4])
            sea_contact = np.einsum("bij,bij->", occ.conj(), contact@occ).real
            results[(i,eta)] = lengths[i]**2*np.r_[bright_read, dark_read, sea_contact]
    return results


def bulk(order, mass, detuning, j, w, lengths, axes):
    pts = (np.arange(order//2)+0.5)*2*np.pi/order
    k = np.stack(np.meshgrid(pts, pts, pts, indexing="ij"), axis=-1).reshape(-1,3)
    overlaps = list(P["routing"].values())
    total = {(i, a): np.zeros(11) for i in axes for a in overlaps}
    for batch in np.array_split(k, math.ceil(len(k)/768)):
        for key, row in projected(batch, mass, detuning, j, w, lengths, axes, overlaps).items():
            total[key] += row/len(k)
    result = {}
    for (i, eta), v in total.items():
        full = v[:5]+v[5:10]
        result[AXES[i]+":"+str(eta)] = dict(electric=float(full[0]), dark_electric=float(v[5]),
                electric_at_omega_m=float(full[1]), pulse_work_per_amplitude_squared=float(full[2]),
                dark_pulse_work=float(v[7]), second_pulse_work=float(full[4]),
                spectral_f_sum_without_pi_over_two=float(full[3]),
                ward_residual=float(v[10]-full[3]))
    for i in axes:
        assert np.isclose(total[(i,0)][10], total[(i,1)][10],rtol=1e-12)
    return result


def direct_point(k, mass, detuning, eta, i):
    h, current = np.zeros((100,100), complex), np.zeros((100,100), complex)
    h[:4,:4] = mass*BETA + np.einsum("i,ijk->jk",np.sin(k),ALPHA)
    current[:4,:4] = np.cos(k[i])*ALPHA[i]
    for tau in range(2):
        col = slice(2*tau,2*tau+2)
        for n, signs in enumerate(itertools.product((-1,1), repeat=3)):
            offset = 4 + (tau*8+n)*6
            h[offset:offset+6,offset:offset+6] = (2*tau-1)*detuning*np.eye(6)
            for l, s in enumerate(signs):
                row = offset + (0 if eta else 2*l)
                block = slice(row,row+2)
                phase = np.exp(1j*s*k[l])
                h[block,col] += np.sqrt(detuning/16)*SPIN[l]*s*(phase-1)
                if l == i:
                    current[block,col] += np.sqrt(detuning/16)*SPIN[l]*1j*phase
    h[:4,4:] = adj(h[4:,:4])
    current[:4,4:] = adj(current[4:,:4])
    e, vec = np.linalg.eigh(h)
    assert np.sum(e < 0) == 50
    bright = abs(abs(e)-detuning) > 1e-7
    assert np.sum(bright) == 8
    strength = abs(adj(vec[:,:50])@current@vec[:,50:])**2
    gap = e[None,50:] - e[:50,None]
    all_lines = readout(gap, strength, mass, detuning)
    dark = ~bright[:50,None] | ~bright[None,50:]
    return [float(all_lines[0]), float(readout(gap, strength*dark, mass, detuning)[0])]


def small_energy(box, mass, gap, overlap, amplitude):
    nx, ny, nz = box
    ident = np.eye(nx)
    shift = np.roll(ident,-1,axis=0)
    px, cx = (shift-shift.T)/(2j), (shift+shift.T)/2
    phase = amplitude*np.cos(2*np.pi*np.arange(nx)/nx)
    sea = 0.
    for ky in 2*np.pi*np.arange(ny)/ny:
        py, cy = np.diag(np.sin(ky+phase)), np.diag(np.cos(ky+phase))
        for kz in 2*np.pi*np.arange(nz)/nz:
            odd = np.kron(px,X)+np.kron(py,Y)+np.kron(np.sin(kz)*ident,Z)
            wilson = np.kron((3-np.cos(kz))*ident-cx-cy,I2) + overlap*np.kron(px@py-py@px,1j*Z)/2
            val, mat = np.linalg.eigh(wilson)
            assert np.min(val) > -1e-11
            relay = (mat*np.sqrt(gap*np.maximum(val,0)))@adj(mat)
            eye = np.eye(2*nx)
            h = np.block([[mass*eye,odd],[odd,-mass*eye]])
            aux = -gap*np.kron(Z,eye)
            coupled = np.kron(I2,relay)
            e = np.linalg.eigvalsh(np.block([[h,coupled],[coupled,aux]]))
            sea += np.sum(e[:4*nx])
    return float(sea/math.prod(box)-46*gap)


def run():
    orig = json.loads((ROOT/P["strain_reference"]).read_text("utf8"))
    hardware = json.loads((ROOT.parent/"3495"/orig["strain_hardware"]).read_text("utf8"))
    gamma = hardware["devices"][orig["handle"]]["gamma_1"]
    strained = P["strained_test"]
    samples = [(m,d,0.,2) for m in P["masses"] for d in P["detunings"]]
    samples.extend((strained["mass"], strained["detuning"], strained["u"], power)
                   for power in strained["powers"])
    result = {}
    for mass, gap, u, power in samples:
        lengths = np.exp(np.array(orig["sigma"])*u)
        j = np.exp(-gamma*(lengths-1))
        axes = range(3) if u else [1]
        args = (mass, gap, j, j**power, lengths, axes)
        report = bulk(P["fine_order"], *args)
        previous = bulk(P["audit_order"], *args)
        for key, row in report.items():
            row["electric_grid_difference"] = abs(row["electric"]-previous[key]["electric"])
            row["pulse_grid_difference"] = abs(row["pulse_work_per_amplitude_squared"]
                                                 -previous[key]["pulse_work_per_amplitude_squared"])
            assert abs(row["ward_residual"]) < 1e-6
        result[f"m{mass}:D{gap}:u{u}:power{power}"] = report
    box = P["small_periodic_box"]
    thin, direct = {}, {}
    k = np.array(P["direct_matrix_point"])[None,:]
    for mass in P["masses"]:
        gap = P["detunings"][0]
        proj = projected(k,mass,gap,np.ones(3),np.ones(3),np.ones(3),[1],[0,1])
        for eta in (0,1):
            key = f"m{mass}:eta{eta}"
            complete = direct_point(k[0],mass,gap,eta,1)
            v = proj[(1,eta)]
            assert np.allclose(complete, [v[0]+v[5],v[5]],rtol=1e-10,atol=1e-12)
            direct[key] = complete
            e0 = small_energy(box,mass,gap,eta,0)
            qhat2 = (2*np.sin(np.pi/box[0]))**2
            curvatures = [4*(small_energy(box,mass,gap,eta,a)-e0)/(a*a*qhat2)
                          for a in P["stripe_amplitudes"]]
            thin[key] = dict(absolute_zero_energy_per_cell=e0,
                             M_at_two_amplitudes=curvatures,
                             extrapolated_M=(4*curvatures[1]-curvatures[0])/3)
    # A loaded control: turn off only the relay contacts, keep the odd hopping.
    pts = (np.arange(P["fine_order"]//2)+0.5)*2*np.pi/P["fine_order"]
    x,y,z = np.meshgrid(pts,pts,pts,indexing="ij")
    odd_only = {}
    for mass in P["masses"]:
        e = np.sqrt(mass**2+np.sin(x)**2+np.sin(y)**2+np.sin(z)**2)
        odd_only[str(mass)] = float(np.mean(np.cos(y)**2*(1-(np.sin(y)/e)**2)/(2*e**3)))
    return dict(bulk=result, real_space_stripe=thin, direct_100_port_electric_and_dark=direct,
                relay_disconnected_with_odd_hopping_electric=odd_only,
                blank_electric=0, blank_magnetic=0)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-8,rel_tol=2e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    res = run()
    path = ROOT/"results.json"
    if parser.parse_args().check:
        assert close(res,json.loads(path.read_text("utf8"))), "3497 results mismatch"
        print("3497 check passed")
    else:
        path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")

