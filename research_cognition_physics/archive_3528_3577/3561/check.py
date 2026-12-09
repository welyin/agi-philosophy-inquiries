"""Three identical spin flips on an infinite line, in relative gaps at fixed total momentum."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def action(w, phase, attraction, bridge):
    # (H + U) in units of the one-flip hopping. Exterior of the numerical box is open.
    y = attraction * w.copy()
    y[0,:] -= attraction*w[0,:]
    y[:,0] -= attraction*w[:,0]
    y[:-1,:] -= phase.conjugate()*w[1:,:]
    y[1:,:] -= phase*w[:-1,:]
    y[:,:-1] -= w[:,1:]
    y[:,1:] -= w[:,:-1]
    y[1:,:-1] -= w[:-1,1:]
    y[:-1,1:] -= w[1:,:-1]
    y[1,0] -= (bridge-1)*w[0,1]
    y[0,1] -= (bridge-1)*w[1,0]
    return y


def evolve(w, q, u, gamma, t):
    # Cosine coefficients of exp(-i x t). Scaling follows the row-sum spectral bound.
    radius = u+6+abs(gamma-1)
    arg = radius*t
    degree = int(arg+18*arg**(1/3)+25)
    mesh = 1 << (2*degree+1).bit_length()
    angles = np.arange(mesh)*2*np.pi/mesh
    co = np.fft.fft(np.exp(-1j*arg*np.cos(angles)))/mesh
    assert np.max(abs(co[degree:degree+10])) < 1e-12
    phase = np.exp(1j*q)
    previous = w
    current = action(w,phase,u,gamma)/radius
    out = co[0]*previous + 2*co[1]*current
    for k in range(2,degree):
        following = (2/radius)*action(current,phase,u,gamma)-previous
        out += (2*co[k])*following
        previous,current = current,following
    return out


def channel(w,q,u,side,cut,nk):
    # A remote pair's calibrated two-flip eigenfunction and the measured third position.
    # Sum over the distant gap first, then project relative to the pair centre.
    n = w.shape[0]
    x = np.arange(1,n+1)
    ks = np.arange(nk)*2*np.pi/nk-np.pi
    z = 2*np.cos(ks/2)/u
    waves = np.sqrt(1-z*z)[:,None]*z[:,None]**(x-1)
    if side == "right":
        distant = np.exp(-1j*np.outer(ks,x[cut-1:])) @ w[cut-1:,:]
        internal = waves*np.exp(-0.5j*np.outer(ks,x))
    else:
        distant = np.exp(-1j*np.outer(q-ks,x[cut-1:])) @ w[:,cut-1:].T
        internal = waves*np.exp(-1j*np.outer(q-ks/2,x))
    prob = abs(np.sum(distant*internal,axis=1))**2/nk
    return ks,prob


def trial(c,u,gamma,extra_cells=0):
    n, q, t = c["gap_cells"]+extra_cells,c["total_wave_number"],c["elapsed"]
    x = np.arange(1,n+1)
    a,b = x[:,None],x[None,:]
    w = (2/u)**(b-1)*np.exp(-(a+b/2-c["initial_separation"])**2/(4*c["width"]**2))
    w = w.astype(complex)/np.linalg.norm(w)
    out = evolve(w,q,u,gamma,t)
    norm = np.linalg.norm(out)**2
    h = lambda state: action(state,np.exp(1j*q),u,gamma)
    initial_energy = np.vdot(w,h(w)).real-u
    final_energy = np.vdot(out,h(out)).real-u*norm
    assert abs(norm-1)<5e-11 and abs(initial_energy-final_energy)<5e-10
    cut,nk = c["exit_separation"],c["components"]
    k,i = channel(w,q,u,"right",cut,nk)
    _,r = channel(out,q,u,"right",cut,nk)
    _,tr = channel(out,q,u,"left",cut,nk)
    # For an incoming pair of momentum k, the other elastic shell root has q'_atom=2d-q_atom.
    d = np.angle(1+np.exp(1j*q)/u)
    predicted_k = 2*(q-d)-k
    energy_above_rest = 2/u*(1-np.cos(k))
    r_infinite = (1-gamma**2)**2/((1-gamma**2)**2+4*gamma**2*np.sin(q-k)**2)
    pair_gain = np.dot(r+tr-i,energy_above_rest)
    single_gain = np.dot(r+tr-i,-2*np.cos(q-k))
    branch_probability_change = (r+tr-i).sum()
    baseline = -u-4/u
    exit_energy_change = pair_gain+single_gain+baseline*branch_probability_change
    return {"single_energy_change_on_identified_branches":single_gain,
            "pair_rest_baseline_probability_correction":baseline*branch_probability_change,
            "identified_branches_total_energy_change":exit_energy_change,
            "initial_bound_probability":i.sum(),"final_reflected":r.sum(),
            "final_transmitted":tr.sum(),"outside_two_exit_readings":1-r.sum()-tr.sum(),
            "unconditional_pair_recoil_energy":np.dot(r+tr,energy_above_rest)-np.dot(i,energy_above_rest),
            "reflected_conditional_pair_energy_above_rest":np.dot(r,energy_above_rest)/max(r.sum(),1e-30),
            "incoming_conditional_pair_energy_above_rest":np.dot(i,energy_above_rest)/i.sum(),
            "elastic_shell_reflected_pair_energy_at_central_k":2/u*(1-np.cos(predicted_k[nk//2])),
            "infinite_binding_reflected_packet":np.dot(i,r_infinite)/i.sum(),
            "gap_box_edge_probability":float(np.sum(abs(out[-3:,:])**2)+np.sum(abs(out[:-3,-3:])**2)),
            "closed_energy_drift":abs(initial_energy-final_energy)}


def compute(c):
    assert c["band_hopping"] == 1
    out = {}
    for u in c["attractions"]:
        for g in c["bridge_amplitudes"]:
            row = trial(c,u,g)
            larger = trial(c,u,g,8)
            row["box_convergence_reflected"] = abs(row["final_reflected"]-larger["final_reflected"])
            assert row["box_convergence_reflected"] < 1e-6
            assert abs(row["outside_two_exit_readings"]) < 0.002
            assert row["initial_bound_probability"] > .999
            out[f"U={u},gamma={g}"] = row
    return out


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=compute(cfg)
    path=HERE/"results.json"
    if parser.parse_args().check:
        saved=json.loads(path.read_bytes())
        for case,row in data.items():
            for k,v in row.items():
                np.testing.assert_allclose(v,saved[case][k],rtol=2e-7,atol=2e-10)
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
