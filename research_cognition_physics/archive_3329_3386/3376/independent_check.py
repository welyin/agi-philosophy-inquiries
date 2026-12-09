"""Microscopic finite-packet flights of both bright copies in a 14-orbital cell."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"../3373/inputs.json").read_text(encoding="utf8"))
RAW = np.array([1.08,.96,1.02])
N = 8192
START, BASELINE = N//4, 256
Q0, SIGMA = .06, .012
I2 = np.eye(2)
X = np.array([[0,1],[1,0]])
Z = np.diag([1.,-1.])
GATES = [1j*X,1j*Z,X@Z]


def matrices(q,axis,f):
    """Both actual members of every high port, including the three dark doublets."""
    d = CFG["high_pair_spacing"]
    k = np.zeros(3)
    k[axis] = q
    lengths = np.sqrt(f*f+d*d*np.roll(f,-1)**2)
    scale = (math.sqrt(1+d*d)/lengths)**3
    hh = np.zeros((14,14),complex)
    dh = np.zeros_like(hh)
    for j in range(3):
        hp = slice(2+4*j,4+4*j)
        hm = slice(4+4*j,6+4*j)
        hop = CFG["beta"]*np.exp(-1j*k[j])*GATES[j]
        for port in [hp,hm]:
            hh[port,:2] = scale[j]*(CFG["alpha"]*I2+hop)/math.sqrt(2)
            if axis==j:
                dh[port,:2] = -1j*scale[j]*hop/math.sqrt(2)
        hh[hp,hm] = CFG["detuning"]/f[(j+1)%3]**3*I2
    return hh+hh.conj().T,dh+dh.conj().T


def bright(h):
    energy,vec = np.linalg.eigh(h)
    # Dark pairs are lower than the transport bands in this working window.
    minus = sum((abs(vec[2+4*j:4+4*j]-vec[4+4*j:6+4*j])**2).sum(axis=0)
                for j in range(3))/2
    mask = minus<1e-8
    assert sum(mask)==8
    return energy[mask],vec[:,mask]


def packet(axis, upper, f):
    h0,dh0=matrices(0,axis,f)
    e0,u0=bright(h0)
    pair=u0[:,-2:] if upper else u0[:,:2]
    slope0=np.linalg.eigvalsh(pair.conj().T@dh0@pair)[1]
    modes=np.arange(1,math.ceil(N*(Q0+4*SIGMA)/(2*math.pi)))
    ks=2*math.pi*modes/N
    select=ks>Q0-4*SIGMA
    ks,modes=ks[select],modes[select]
    amp=np.exp(-.25*((ks-Q0)/SIGMA)**2)
    # Smoothly taper the outer 0.5 sigma of the exactly finite support.
    edge=np.clip((4-abs(ks-Q0)/SIGMA)/.5,0,1)
    amp*=np.sin(math.pi*edge/2)**2
    amp/=np.linalg.norm(amp)
    states=[]
    energies=[]
    slopes=[]
    other=[]
    bright_overlap=[]
    drive=np.array([1,1j])/math.sqrt(2)
    for k in ks:
        h,dh=matrices(k,axis,f)
        e,v=bright(h)
        index=7 if upper else 1
        state=v[:,index].copy()
        # Matched energy-filtered park drive defines the relative phases.
        overlap=np.vdot(state[:2],drive)
        assert abs(overlap)>.01
        bright_overlap.append(abs(overlap))
        state*=overlap/abs(overlap)
        states.append(state)
        energies.append(e[index])
        slopes.append(np.vdot(state,dh@state).real)
        all_levels=np.linalg.eigvalsh(h)
        other.append(np.sort(abs(all_levels-e[index]))[1])
    states=amp[:,None]*np.array(states)
    energies=np.array(energies)
    slopes=np.array(slopes)
    cell_velocity=amp**2@slopes
    # Slab includes the half boundary cell. All 14 reservoirs are counted.
    def distribution(time):
        coeff=np.zeros((N,14),complex)
        phase=np.exp(-1j*((energies-e0[-1 if upper else 0])*time+ks*START))
        coeff[modes]=states*phase[:,None]
        return (abs(np.fft.ifft(coeff,axis=0,norm="ortho"))**2).sum(axis=1)
    def gone(time):
        prob=distribution(time)
        plane=START+BASELINE
        return prob[plane+1:].sum()+prob[plane]/2
    initial=distribution(0)
    assert abs(initial.sum()-1)<1e-11 and gone(0)<2e-5
    arrival=[]
    for target in [.49,.50,.51]:
        left,right=.80*BASELINE/cell_velocity,1.2*BASELINE/cell_velocity
        assert gone(left)<target<gone(right)
        for _ in range(32):
            mid=(left+right)/2
            if gone(mid)<target: left=mid
            else: right=mid
        arrival.append((left+right)/2)
    late=distribution(arrival[1])
    mean_motion=np.arange(N)@(late-initial)
    assert abs(mean_motion/arrival[1]-cell_velocity)<1e-7
    t0=arrival[1]
    return {"axis":"xy"[axis],"family":"high" if upper else "low",
            "node_speed_lab":slope0*f[axis],"mean_group_speed_lab":cell_velocity*f[axis],
            "minmax_group_cells":[min(slopes),max(slopes)],"physical_baseline":BASELINE*f[axis],
            "mean_energy":amp**2@energies,"energy_rms":math.sqrt(amp**2@(energies-amp**2@energies)**2),
            "smallest_separation_same_k":min(other),"slab_crossings_times":arrival,
            "park_overlap_min":min(bright_overlap),
            "gaussian_selectivity_leakage_bound":math.exp(-min(other)**2/(2*.00025**2))/min(bright_overlap)**2,
            "speed_from_t50_lab":BASELINE*f[axis]/t0,
            "initial_spatial_rms_cells":math.sqrt(initial@(np.arange(N)-initial@np.arange(N))**2),
            "boundary_tail_t50":late[:N//8].sum()+late[3*N//4:].sum()}


def calc():
    rows=[packet(axis,high,RAW) for high in [False,True] for axis in range(2)]
    # t_hy t_lx/(t_hx t_ly) for the four matched detector baselines.
    lowx,lowy,highx,highy=rows
    t=np.array([r["slab_crossings_times"] for r in rows])
    ratio=lambda v:v[0]*v[3]/(v[1]*v[2])
    lo,hi=t[:,0]-2,t[:,2]+2
    bounds=[lo[0]*lo[3]/(hi[1]*hi[2]),hi[0]*hi[3]/(lo[1]*lo[2])]
    rv=highx["node_speed_lab"]*lowy["node_speed_lab"]/(highy["node_speed_lab"]*lowx["node_speed_lab"])
    iso=RAW/np.cbrt(np.prod(RAW))
    mus=np.prod(RAW)
    for k in [0,Q0,.10]:
        for axis in [0,1]:
            np.testing.assert_allclose(matrices(k,axis,iso)[0],matrices(k,axis,RAW)[0]*mus,atol=3e-14)
    assert bounds[0]>1 and abs(rv/ratio(t[:,1])-1)<.05
    return {"cell_chain":N,"q0":Q0,"sigma_q":SIGMA,"original_f":RAW.tolist(),
            "geometry_volume_ratio":mus,"isochoric_f":iso.tolist(),"isochoric_times_multiplier":1/mus,
            "isochoric_speed_in_lab_multiplier":mus**(2/3),
            "packets":rows,"node_speed_cross_ratio":rv,"t50_cross_ratio":ratio(t[:,1]),
            "slab_1pct_prob_and_two_time_units_cross_ratio":bounds}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=5e-12),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    payload=calc()
    path=HERE/"independent_results.json"
    if args.check:
        compare(payload,json.loads(path.read_text(encoding="utf8")))
        print("3376 microscopic finite-packet detector planes verified")
    else:
        path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf8")
