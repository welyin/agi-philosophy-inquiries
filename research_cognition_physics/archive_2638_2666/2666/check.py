"""A conserved carrier pays for link rest-length changes; pressure is read through matter work."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
spec=importlib.util.spec_from_file_location("paid_layers",ROOT.parent/"2664/check.py")
layers=importlib.util.module_from_spec(spec)
spec.loader.exec_module(layers)
N=P["sites"]
GAIN=P["gain"]
QUANTUM=P["energy_quantum"]
D=np.eye(N)-np.roll(np.eye(N),1,axis=1)
# D maps site potentials to phi_j - phi_(j+1).
assert np.array_equal(D@np.arange(N),np.arange(N)-np.roll(np.arange(N),-1))
L=D.T@D


def collision_groups():
    # Lorentz boost of opposite COM momenta parallel or perpendicular to the boost.
    com_E,com_p,beta=1.25,.75,.6
    gamma=1/np.sqrt(1-beta**2)
    def pair(along):
        states=[]
        for sign in (-1,1):
            px,py=(sign*com_p,0.) if along else (0.,sign*com_p)
            states.append([gamma*(com_E+beta*px),gamma*(px+beta*com_E),py])
        return np.array(states)
    a,b=pair(True),pair(False)
    assert np.allclose(a.sum(axis=0),b.sum(axis=0))
    for group in (a,b):
        assert np.allclose(group[:,0]**2-(group[:,1:]**2).sum(axis=1),1.)
    def transverse(group):
        return float(np.sum(np.sum(group[:,1:]**2,axis=1)/(2*group[:,0])))
    return a[:,0],b[:,0],4*transverse(a),4*transverse(b)


EA,EB,PA,PB=collision_groups()
GROUP_E=4*sum(EA)
DP=PB-PA


def profile(mode):
    raw=2*np.cos(2*np.pi*mode*np.arange(N)/N)
    out=np.rint(raw).astype(int)
    assert np.max(abs(out-raw))<1.e-12
    return out


def energy_read(energies):
    n=P["register_size"]
    time_bins=np.arange(n)
    for energy in energies:
        fourier=np.exp(-2j*np.pi*time_bins*(energy/QUANTUM)/n)/np.sqrt(n)
        amplitude=np.fft.ifft(fourier)*np.sqrt(n)
        correct=int(round(energy/QUANTUM))
        assert 0<=correct<n and abs(abs(amplitude[correct])-1)<1.e-12


def pay_transfer(counts, bins, ticks, K):
    # Station increments give integer signed routes. One edge gate per real incident particle.
    paid=0.
    peaks=0
    for edge,amount in enumerate(layers.integral_hops(counts)):
        sign=int(np.sign(amount))
        for _ in range(abs(amount)):
            for n in bins:
                initial=ticks[edge]
                ticks[edge] -= sign*n
                paid+=(1+K)*(GAIN*QUANTUM)**2*(ticks[edge]**2-initial**2)/2
                peaks=max(peaks,abs(ticks[edge]))
    return paid,peaks


def run_load(K,rest,move_a,collide):
    assert np.min(P["base_rest"]+rest)>=0
    assert np.min(P["base_A"]+move_a-collide)>=0 and np.min(P["base_B"]+collide)>=0
    nA=P["base_A"]+move_a-collide
    nB=P["base_B"]+collide
    ticks=np.zeros(N,dtype=int)
    paid_r,peak_r=pay_transfer(rest,[16],ticks,K)
    packet_bins=list(np.rint(EA/QUANTUM).astype(int))*4
    paid_a,peak_a=pay_transfer(move_a,packet_bins,ticks,K)
    J=GAIN*QUANTUM*ticks
    rho=rest+GROUP_E*move_a
    pressure=PA*move_a+DP*collide
    assert np.allclose(D.T@J,GAIN*rho) and abs(J.mean())<1.e-12
    force=GAIN*(P["clock_gear"]*rho+2*P["scale_gear"]*pressure)
    phi,_,captured=layers.settle(D.T@J+force/K)
    to_heat=K*captured
    energy=(J@J)/2+K*np.sum((D@phi-J)**2)/2-force@phi
    paid=paid_r+paid_a
    assert abs(paid-energy-to_heat)<1.e-12
    # The self-consistent clock and ruler energy is convex, and its residual can be bounded
    # from above at this measured linear equilibrium; no phase cancellation is used here.
    backing=P["base_rest"]+GROUP_E*(P["base_A"]+P["base_B"])
    sum_mass=backing+P["base_rest"]+rest+GROUP_E*(nA+nB)
    twice_remainder=25/16*GAIN**2*np.sum(sum_mass*np.exp(1.25*GAIN*abs(phi))*phi**2)
    return -2*energy,paid,to_heat,twice_remainder,phi,max(peak_a,peak_r)


def evaluate(K):
    w=profile(P["mode"])
    zero=np.zeros(N,dtype=int)
    mode_norm=4*np.sin(np.pi*P["mode"]/N)**2/(GAIN**2*(w@w))
    results=[]
    bounds=[]
    for a,b in [(1,0),(0,1),(1,1),(1,-1)]:
        value,_,_,bound,_,_=run_load(K,8*a*w,zero,b*w)
        results.append(value*mode_norm)
        bounds.append(bound*mode_norm)
    matrix=np.array([[results[0]/64,(results[2]-results[3])/(32*DP)],
                     [(results[2]-results[3])/(32*DP),results[1]/DP**2]])
    target=np.array([[.5,1.],[1.,0.]])
    u=np.array([.75,1.])
    assert np.max(abs(matrix-target-np.outer(u,u)/K))<1.e-10
    error_bound=max(bounds[0]/64,(bounds[2]+bounds[3])/(32*DP),bounds[1]/DP**2)
    wh=profile(P["other_mode"])
    value,paid,heat,bound,phi,peaks=run_load(K,zero,wh,w)
    rr=GROUP_E*wh
    pp=PA*wh+DP*w
    f=.75*rr+pp
    G=np.linalg.pinv(L)
    predicted=(.5*rr@G@rr+2*rr@G@pp+f@G@f/K)*GAIN**2
    assert abs(value-predicted)<1.e-12
    # Difference of two real receiver sites removes the reference pin's arbitrary constant.
    port=GAIN*(G@(rr+f/K))
    assert abs((phi[1]-phi[4])-(port[1]-port[4]))<1.e-12
    return {"matrix":np.round(matrix,9).tolist(),"linear_max_entry_error":round(1/K,9),
            "additional_nonlinear_matrix_error_bound":round(float(error_bound),9),
            "held_out_two_mode_receiver_phi_1_minus_4":round(float(phi[1]-phi[4]),11),
            "held_out_energy_statistic":round(float(value),11),"held_out_bank_paid":round(float(paid),11),
            "held_out_brake_heat":round(float(heat),11),"maximum_edge_balance_ticks":int(peaks)}


def peak_route_inventory(edges, supply):
    """Execute the registered net flows in an order that never borrows absent particles."""
    n = len(edges)
    stock = np.full(n, supply, dtype=int)
    outgoing = [[] for _ in range(n)]
    upstream = np.zeros(n, dtype=int)
    for j, flow in enumerate(edges):
        if flow == 0:
            continue
        start, end = ((j+1) % n, j) if flow > 0 else (j, (j+1) % n)
        outgoing[start].append((end, abs(int(flow))))
        upstream[end] += 1
    ready = [j for j in range(n) if upstream[j] == 0]
    visited = 0
    peak = supply
    while ready:
        j = ready.pop()
        visited += 1
        for receiver, number in outgoing[j]:
            assert stock[j] >= number
            stock[j] -= number
            stock[receiver] += number
            peak = max(peak, int(stock[receiver]))
            upstream[receiver] -= 1
            if upstream[receiver] == 0:
                ready.append(receiver)
    assert visited == n
    assert np.array_equal(stock, supply + edges - np.roll(edges, 1))
    return peak


def finite_cell_window(mode):
    # Exact continuum energy of the same piecewise-uniform preparation.
    n, amplitude, gain, stiffness = 128, 256, 2.**-16, 256
    half = np.rint(amplitude*np.sin(2*np.pi*mode*(np.arange(n//2)+.5)/n)).astype(int)
    edges = np.r_[half, -half if mode%2 else half]
    assert edges.sum()==0
    density = edges-np.roll(edges,1)
    supply = int(max(abs(density)))+4
    grid = float(edges@edges)
    cell = float(np.sum(edges**2+edges*np.roll(edges,1)+np.roll(edges,1)**2)/3)
    assert abs(grid-cell-density@density/6)<1.e-8
    shape = np.r_[0.,-np.cumsum(edges)[:-1]]
    assert np.array_equal(shape-np.roll(shape,-1),edges)
    nonlinear=[]
    for a,b in ((1,0),(0,1),(1,1),(1,-1)):
        phi = gain*(a+(.75*a+b*DP)/stiffness)*shape
        material_energy=2*supply*(1+2*GROUP_E)+a*density
        nonlinear.append(25/16*np.sum(material_energy*np.exp(1.25*gain*abs(phi))*phi**2)/cell)
    nerr=max(nonlinear[0],nonlinear[1]/DP**2,(nonlinear[2]+nonlinear[3])/(4*DP))
    total=abs(grid/cell-1)+grid/(stiffness*cell)+nerr
    assert total < .009
    return {"sites":n,"stiffness":stiffness,"gain":gain,"base_count_per_inventory":supply,
            "peak_intermediate_rest_inventory":peak_route_inventory(edges,supply),
            "actual_rest_transfers":int(np.sum(abs(edges))),"relative_cell_green_difference":round(grid/cell-1,9),
            "nonlinear_bound":round(float(nerr),9),"total_entrywise_mechanism_bound":round(float(total),9)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    energy_read([1.,*EA,*EB])
    data={"round":2666,"energy_quanta_colliding_pair":[np.rint(EA/QUANTUM).astype(int).tolist(),
                                                      np.rint(EB/QUANTUM).astype(int).tolist()],
          "equal_energy_per_four_pairs":GROUP_E,"packet_pressure_before_after":np.round([PA,PB],10).tolist(),
          "packet_pressure_change":round(DP,10),"stiffness_trials":{str(k):evaluate(k) for k in P["stiffness"]},
          "piecewise_uniform_effective_continuum":{str(m):finite_cell_window(m) for m in (1,2,3)}}
    blob=json.dumps(data,indent=2,sort_keys=True)+"\n"
    path=ROOT/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=data:
            raise SystemExit("2666 replay differs")
    else:
        path.write_text(blob,encoding="utf-8")
    print("2666 main",hashlib.sha256(blob.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
