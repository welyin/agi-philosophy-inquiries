"""Count reflected packets on rest and boosted clock cuts; compare measured stress."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def positions(phase, length):
    return length - np.abs(np.remainder(phase, 4 * length) - 2 * length)


def signs(phase, length):
    return np.where(np.remainder(phase, 4 * length) < 2 * length, 1, -1)


def at_tilt(phase, dot_velocity, length):
    # q = u - (v.n) x(u), monotone with |u-q| <= |v.n| L.
    lo, hi = phase - length, phase + length
    for _ in range(46):
        mid = (lo + hi) / 2
        lower = mid - dot_velocity * positions(mid, length) < phase
        lo, hi = np.where(lower, mid, lo), np.where(lower, hi, mid)
    return (lo + hi) / 2


def wall_transfer(phase, tilt_phase, length):
    # At wall m, incoming sign is (-1)^(m-1). Crossing backwards reverses it.
    result = np.zeros_like(phase)
    walls = range(int(np.floor(min(phase.min(), tilt_phase.min())/(2*length))),
                  int(np.ceil(max(phase.max(), tilt_phase.max())/(2*length)))+1)
    for m in walls:
        wall = 2 * length * m
        orientation = ((phase < wall) & (wall <= tilt_phase)).astype(int)
        orientation -= ((tilt_phase < wall) & (wall <= phase)).astype(int)
        result += 2*(1 if m % 2 else -1)*orientation
    return result


def sample_material(cfg, velocity, axes, loads, ballast):
    length, count = cfg["half_length"], cfg["phase_grid"]
    phases = (np.arange(count) + cfg["phase_offset"]) * 4 * length/count
    speed_sq = velocity @ velocity
    gamma = 1 / np.sqrt(1 - speed_sq)
    energy = np.full(count, ballast, dtype=float)
    momentum = np.zeros((count, 3))
    wall = np.zeros_like(momentum)
    for axis, load in zip(axes, loads):
        for offset in (0, 2*length):
            q = phases + offset
            u = at_tilt(q, velocity @ axis, length)
            assert np.max(np.abs(u-q-(velocity@axis)*positions(u,length))) < 2e-13
            energy += load/2
            momentum += (load/2)*signs(u,length)[:,None]*axis
            wall += (load/2)*wall_transfer(q,u,length)[:,None]*axis
    assert np.max(np.abs(momentum+wall)) < 1e-12
    projected = momentum @ velocity
    boosted_energy = gamma*(energy-projected)
    boosted_momentum = momentum + (gamma*gamma/(gamma+1)*projected-gamma*energy)[:,None]*velocity
    return float(boosted_energy.mean()), boosted_momentum.mean(axis=0), wall.mean(axis=0)


def unit(vector):
    return np.asarray(vector)/np.linalg.norm(vector)


def cleaned(value):
    return np.round(value, 7).tolist()


def evaluate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    speed = cfg["boost_speed"]
    gamma = 1/np.sqrt(1-speed**2)
    v = np.array([speed,0.,0.])
    unit_x,unit_y=np.eye(3)[:2]
    pair=cfg["paired_energy"]
    examples=[sample_material(cfg,v,[axis],[pair],0) for axis in (unit_x,unit_y)]
    assert abs(examples[0][0]-gamma*pair*(1+speed**2)) < 1e-9
    assert abs(examples[1][0]-gamma*pair) < 1e-9
    axes=[unit(a) for a in cfg["material_axes"]]
    weights=cfg["pair_energies"]
    stress=sum(w*np.outer(a,a) for w,a in zip(weights,axes))
    ballast=cfg["rest_ballast_energy"]
    total=ballast+sum(weights)
    projections=[]
    for direction in cfg["stress_directions"]:
        u=unit(direction)
        observed=sample_material(cfg,speed*u,axes,weights,ballast)[0]
        projections.append((observed/gamma-total)/speed**2)
    reconstruction=np.diag(projections[:3])
    for k,(i,j) in enumerate(((0,1),(0,2),(1,2)),3):
        reconstruction[i,j]=reconstruction[j,i]=projections[k]-(projections[i]+projections[j])/2
    error=float(np.linalg.norm(reconstruction-stress,ord=2))
    assert error < 0.004
    v=np.array(cfg["heldout_velocity"])
    e,p,wall=sample_material(cfg,v,axes,weights,ballast)
    g=1/np.sqrt(1-v@v)
    closed_energy=e-g*(v@wall)
    closed_momentum=p+wall+g*g/(g+1)*(v@wall)*v
    assert abs(closed_energy-g*total)<1e-9 and np.linalg.norm(closed_momentum+g*total*v)<1e-9
    predicted=g*(total+v@reconstruction@v)
    assert abs(predicted-e)<0.001
    return {"round":2751,"paired_rest_energy":pair,"parallel_transverse_boosted_load_energy":[cleaned(x[0]) for x in examples],
            "parallel_transverse_boosted_load_momentum":[cleaned(x[1]) for x in examples],
            "parallel_transverse_oriented_wall_impulse_rest_components":[cleaned(x[2]) for x in examples],
            "six_cut_measured_stress":cleaned(reconstruction),"direct_stress":cleaned(stress),
            "stress_operator_norm_error":cleaned(error),"heldout_predicted_and_counted_energy":cleaned(np.array([predicted,e])),
            "wall_closed_heldout_energy":cleaned(closed_energy),"all_phase_histories_closed":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    output=HERE/"results.json"
    if args.check:
        assert output.read_bytes()==raw
    else:
        output.write_bytes(raw)
    print("2751 verified",hashlib.sha256(raw).hexdigest()[:12])
