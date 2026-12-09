"""The actual common AB electrode, a static isospectral move, and its pulse work."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
THIRD = 2*np.pi/3
PULSE = .18


def ring(x, y, delta, anchor, flux=0., phase=0.):
    onsite = np.full(4, float(delta))
    onsite[anchor] = 0.
    h = np.diag(onsite).astype(complex)
    # Both rings here traverse AB forward; reverse the zx flux label separately.
    for i, (t, angle) in enumerate([(x, phase), (y, 0), (x, 0), (y, flux)]):
        j = (i+1) % 4
        h[j,i] = -t*np.exp(1j*angle)
        h[i,j] = h[j,i].conjugate()
    return h


def cold(x, y, delta, anchor):
    e = [np.linalg.eigvalsh(ring(x,y,delta,anchor,flux))[0] for flux in [0.,THIRD,-THIRD]]
    assert abs(e[1]-e[2]) < 1e-12
    return np.array(e), (e[1]-e[0])*2/3


def match_private_bond(x, y, delta, target):
    lo, hi = y, 8.
    assert cold(x,lo,delta,0)[1] < target < cold(x,hi,delta,0)[1]
    for _ in range(60):
        mid = (lo+hi)/2
        if cold(x,mid,delta,0)[1] < target:
            lo = mid
        else:
            hi = mid
    result = (lo+hi)/2
    assert abs(cold(x,result,delta,0)[1]-target) < 8e-15
    return result


def pulse_record(h, hdrive, j, contact, times):
    e, v = np.linalg.eigh(h)
    gap = e[1:]-e[0]
    g = v[:,0]
    w = abs(v[:,1:].conj().T @ j @ g)**2
    hessian_contact = np.vdot(g,contact@g).real
    gapdrive, vd = np.linalg.eigh(hdrive)
    initial = vd.conj().T @ g
    windows=[]
    for t in times:
        final = vd @ (np.exp(-1j*gapdrive*t)*initial)
        occupation=abs(v.conj().T@final)**2
        work=occupation[1:]@gap
        assert abs(work-(np.vdot(final,h@final).real-e[0]))<1e-12
        windows.append({"work_after_return":work, "excitation_probability":occupation[1:].sum(),
                        "weak_work_per_phase_squared":4*np.sum(w/gap*np.sin(gap*t/2)**2),
                        "final_AB_derivative_of_H":np.vdot(final,j@final).real})
    return {"gaps":gap,"AB_current_spectral_weights":w,"contact_term":hessian_contact,
            "work_time_lipschitz":np.linalg.norm(1j*(hdrive@h-h@hdrive),2),
            "dc_kernel":hessian_contact-2*sum(w/gap),"euclidean_omega_squared_coefficient":2*sum(w/gap**3),
            "windows":windows}


def run():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    s=json.loads((HERE/inp["spacing_source"]).read_text(encoding="utf8"))["selected_spacing_in_s"]
    lengths=s*np.array(inp["length_factors_xyz"])
    x,y,z=lengths*np.exp((1-lengths**2)/2)
    base=inp["working_detuning"]
    alternative=inp["ring_detunings"][1]
    times=[np.pi/(2*x),np.pi/x]
    shared_derivative=np.zeros((4,4),complex)
    shared_derivative[1,0]=-1j*x
    shared_derivative[0,1]=1j*x
    contact=np.zeros((4,4),complex)
    contact[1,0]=contact[0,1]=x
    records=[]
    for b in [y,z]:
        energies, limit=cold(x,b,base,0)
        new = match_private_bond(x,b,alternative,limit)
        group=[]
        for anchor,delta,bond in [(0,base,b),(2,base,b),(0,alternative,new)]:
            e,c=cold(x,bond,delta,anchor)
            assert np.allclose(e-e[0],energies-energies[0],atol=1e-13)
            a=pulse_record(ring(x,bond,delta,anchor),ring(x,bond,delta,anchor,phase=PULSE),
                           shared_derivative,contact,times)
            a.update({"anchor_index":anchor,"detuning":delta,"perpendicular_bond":bond,"K":c})
            group.append(a)
        for flux in [.37,1.21,2.6,THIRD,-THIRD]:
            assert np.allclose(np.linalg.eigvalsh(ring(x,b,base,0,flux)),
                               np.linalg.eigvalsh(ring(x,b,base,2,flux)),atol=5e-13)
        assert abs(group[0]["dc_kernel"]-group[1]["dc_kernel"])<2e-14
        records.append(group)
    def cargo(angle):
        return np.array([[0,-x*np.exp(-1j*angle)],[-x*np.exp(1j*angle),0]])
    open_cargo=pulse_record(cargo(0),cargo(PULSE),shared_derivative[:2,:2],contact[:2,:2],times)
    assert open_cargo["windows"][1]["excitation_probability"]<1e-25
    full=[[open_cargo["windows"][i]["work_after_return"]+
           sum(v[j]["windows"][i]["work_after_return"] for v in records) for i in range(2)] for j in range(3)]
    radius=.002
    intervals=[]
    for j in range(3):
        slope=open_cargo["work_time_lipschitz"]+sum(v[j]["work_time_lipschitz"] for v in records)
        intervals.append([max(0.,full[j][1]-radius*slope),full[j][1]+radius*slope])
    assert intervals[1][1]<intervals[0][0]
    return {"pulse_phase":PULSE,"times":times,
            "index_order_of_samples":["reference","low_site_opposite_AB","changed_detuning_same_Z3_energy"],
            "rings_xy_xz":records,"open_cargo":open_cargo,"full_device_work_by_sample_time":full,
            "independent_clock_error":radius,"last_window_rigorous_work_intervals":intervals}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),11)+0.
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=clean(run())
    path=HERE/"independent_results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf8"))
        print("3595 independent OK")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
