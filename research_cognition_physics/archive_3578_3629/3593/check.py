"""Boundary work/current calibration and independent finite-strip packet readout."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STEPS = [(1, 0), (0, 1), (-1, 1)]


def graph(nx, ny, sample, p):
    edges = []
    faces = []
    for y in range(ny):
        for x in range(nx):
            for axis, (dx, dy) in enumerate(STEPS):
                parity = x % 2 if sample == "columns" else y % 2
                weight = p["weak_weight"] if axis == 0 and parity == 0 else p["strong_weight"]
                edges.append(((x, y), (x+dx, y+dy), weight))
                ups = [(x,y), (x,y), (x-1,y)]
                downs = [(x,y-1), (x-1,y), (x-1,y)]
                faces.append((ups[axis], downs[axis]))
    return edges, faces


def boundary_response(theta, box, data, detuning):
    nx, ny = box
    source, target, weights = data
    displacement = np.tile(np.array(STEPS) / box, (nx * ny, 1))
    phase = np.exp(1j * (displacement @ theta))
    differences = np.zeros((len(weights), nx*ny), complex)
    rows = np.arange(len(weights))
    differences[rows, source] -= 1
    differences[rows, target] += phase
    laplacian = differences.conj().T @ (weights[:, None]*differences)
    vals, vec = np.linalg.eigh(laplacian)
    psi = vec[:, 0]
    delta = differences @ psi
    derivative = 2*np.real((weights * delta.conj() * 1j*phase*psi[target]) @ displacement)
    lam = max(vals[0], 0.)
    work = 2*lam/(detuning + np.sqrt(detuning**2+4*lam))
    return work, derivative/(detuning+2*work), vals[:2]


def calibrate(sample, p):
    box = np.array(p["calibration_box"])
    nx, ny = box
    edges, faces = graph(nx, ny, sample, p)
    def ix(xy):
        return xy[0] % nx + nx*(xy[1] % ny)
    e_data = (np.array([ix(a) for a,b,w in edges]), np.array([ix(b) for a,b,w in edges]),
              np.array([w for a,b,w in edges]))
    triangles = [[] for _ in range(2*nx*ny)]
    for (_,_,w), (up,down) in zip(edges, faces):
        triangles[2*ix(up)].append(w)
        triangles[2*ix(down)+1].append(w)
    inv_k2 = [1/(2*(x*y+y*z+z*x)) for x,y,z in triangles]
    mass = sum(inv_k2)
    detuning = p["calibration_node_detuning"]
    rows = []
    for step in p["twist_steps"]:
        work, current, columns, gaps = [], [], [], []
        for unit in np.eye(2):
            parts = [boundary_response(sign*step*unit, box, e_data, detuning) for sign in [-1, 1]]
            wp = (parts[1][0]+parts[0][0])/2
            torque = (parts[1][1]-parts[0][1])/2
            work.append(wp)
            current.append(torque)
            columns.append((detuning+2*wp)*torque/(2*step))
            gaps.extend([r[2][1]-r[2][0] for r in parts])
        matrix = np.array(columns).T
        symmetric = (matrix + matrix.T)/2
        determinant = np.linalg.det(symmetric) * (nx*ny)**2
        gain = np.sqrt(determinant*mass/(nx*ny))
        covariance_error = ((detuning+2*max(work))*p["torque_absolute_error_per_read"]
            + 2*p["work_absolute_error_per_read"] * (np.max(abs(np.array(current)))
            + p["torque_absolute_error_per_read"])) / (2*step)
        rows.append({"twist": step, "work": work, "currents_per_load": current,
                     "twist_mobility": symmetric, "determinant_P": determinant, "gain": gain,
                     "smallest_mobility": np.linalg.eigvalsh(symmetric)[0],
                     "entry_instrument_error_bound": covariance_error,
                     "spectral_gap_in_laplacian_at_loaded_points_min": min(gaps)})
    # Independent exact benchmark for this particular material, never used by the controller.
    w = (p["weak_weight"]+p["strong_weight"])/2
    contrast = (p["strong_weight"]-p["weak_weight"])**2 / (4*(1+w))
    exact = 1+2*(w - (contrast if sample=="columns" else 0.))
    ideal_gain = np.sqrt(exact*mass/(nx*ny))
    return {"face_mass": mass, "exact_check_determinant": exact, "exact_check_gain": ideal_gain,
            "readings": rows}


def compact_blocks(p):
    # One material period: two vertex and four face registers. Rows are real edges.
    edges, faces = graph(2, 1, "columns", p)
    triangles = [[] for _ in range(4)]
    for (_,_,w),(a,b) in zip(edges,faces):
        triangles[2*(a[0]%2)].append(w)
        triangles[2*(b[0]%2)+1].append(w)
    kappa = np.array([np.sqrt(2*(x*y+y*z+x*z)) for x,y,z in triangles])
    def blocks(k):
        def register(xy):
            parity = xy[0] % 2
            phase = np.exp(1j*k*(xy[0]//2 + 2*xy[1]))
            return parity, phase
        node = np.zeros((6,2), complex)
        face = np.zeros((6,4), complex)
        for e, ((s,d,w),(a,b)) in enumerate(zip(edges,faces)):
            i,z = register(s)
            j,v = register(d)
            node[e,i] -= np.sqrt(w)*z
            node[e,j] += np.sqrt(w)*v
            ia,za = register(a)
            ib,zb = register(b)
            orient = [1,-1,1][e%3]
            face[e,2*ia] -= orient * za*kappa[2*ia]/np.sqrt(w)
            face[e,2*ib+1] += orient * zb*kappa[2*ib+1]/np.sqrt(w)
        assert np.max(abs(face.conj().T @ node)) < 1e-13
        return node, face
    return blocks, kappa


def finite_loading(p):
    # Distributed flat twists preserve the two-column translation symmetry.
    edges,_ = graph(2,1,"columns",p)
    displacements = np.tile(np.array(STEPS)/p["calibration_box"], (2,1))
    weights = np.sqrt([w for _,_,w in edges])
    left = np.array([a[0]%2 for a,_,_ in edges])
    right = np.array([b[0]%2 for _,b,_ in edges])
    rows = np.arange(6)
    def build(phase):
        src = np.zeros((6,2), complex)
        src[rows,left] -= weights
        z = weights*np.exp(1j*(displacements@phase))
        src[rows,right] += z
        h = np.zeros((8,8), complex)
        h[2:,:2] = src
        h[:2,2:] = src.conj().T
        h[:2,:2] = p["calibration_node_detuning"]*np.eye(2)
        def current(state):
            return 2*np.real((state[2:].conj()*1j*z*state[right])@displacements)
        return h,current
    records = []
    theta = p["twist_steps"][-1]
    steps = p["calibration_ramp_steps"]
    for unit in np.concatenate((np.eye(2), -np.eye(2))):
        final, current = build(theta*unit)
        vals, vecs = np.linalg.eigh(final)
        target = vecs[:, -2]
        for duration in p["calibration_ramp_times"]:
            state = np.zeros(8,complex)
            state[:2] = 1/np.sqrt(2)
            for j in range(steps):
                x = (j+.5)/steps
                shape = x**3*(10+x*(-15+6*x))
                h,_ = build(theta*shape*unit)
                es,modes = np.linalg.eigh(h)
                state = modes @ (np.exp(-1j*duration*es/steps)*(modes.conj().T@state))
            records.append({"twist":theta*unit, "duration":duration,
                 "infidelity":max(0.,1-abs(np.vdot(target,state))**2),
                 "signed_excess_work":np.vdot(state,final@state).real-vals[-2],
                 "endpoint_current_error":current(state)-current(target)})
    return records


def calculate_packet(p, center, width, gain, spectral, initial):
    size = p["strip_slices"]
    k = 2*np.pi*np.fft.fftfreq(size)
    envelope = np.exp(-(((k-center+np.pi)%(2*np.pi)-np.pi)/(2*width))**2)
    envelope /= np.linalg.norm(envelope)
    # Explicit discarded L2 norm controls the error in the receiver amplitude.
    keep = envelope > 1e-12
    discarded_norm = np.linalg.norm(envelope[~keep])
    k, envelope = k[keep], envelope[keep]
    readers = []
    for name, factor in [("node",1.),("face",gain)]:
        freq, vectors = spectral[name]
        freq, vectors = freq[keep]*factor, vectors[keep]
        source = initial[name]
        coefficients = np.einsum("kri,r->ki",vectors.conj(),source)
        amplitudes = vectors * coefficients[:,None,:]
        extra_weight = np.sum((envelope**2)*np.sum(abs(coefficients[:,1:])**2,axis=1))
        times = []
        for at in p["detector_slices"]:
            signal = amplitudes * (envelope*np.exp(1j*at*k))[:,None,None] / np.sqrt(size)
            def probability(t):
                psi = np.einsum("kri,ki->r",signal,np.cos(freq*t),optimize=False)
                return float(np.vdot(psi,psi).real)
            vmin,vmax=p["speed_search_interval"]
            grid=np.arange(at/vmax,at/vmin+p["time_grid"]*.5,p["time_grid"])
            vals=np.array([probability(t) for t in grid])
            i=int(np.argmax(vals))
            assert 0<i<len(grid)-1
            # Golden search in the preselected first packet window, around the largest peak.
            l,r=grid[i-1],grid[i+1]
            for _ in range(37):
                u=l+(r-l)*.38196601125
                v=r-(r-l)*.38196601125
                if probability(u)>probability(v):
                    r=v
                else:
                    l=u
            t=(l+r)/2
            times.append({"slice":at, "peak_time":t, "largest_sample_time":grid[i], "probability":probability(t),
                          "initial_slice_probability":probability(0.)})
        readers.append({"department":name, "nonacoustic_initial_weight":extra_weight, "readers":times})
    delays=[row["readers"][1]["peak_time"]-row["readers"][0]["peak_time"] for row in readers]
    return {"carrier_phase":center, "rms_phase_width":width, "discarded_amplitude_norm_times_1e12":discarded_norm*1e12,
            "readout":readers, "between_plane_delays":delays, "face_over_node_delay":delays[1]/delays[0]}


def run(p):
    samples={name:calibrate(name,p) for name in ["columns","rows"]}
    gain=samples["columns"]["readings"][-1]["gain"]
    blocks,kappa=compact_blocks(p)
    wave=2*np.pi*np.fft.fftfreq(p["strip_slices"])
    matrices=[blocks(k) for k in wave]
    spectral={}
    for idx,name in enumerate(["node","face"]):
        a=np.array([pair[idx] for pair in matrices])
        vals,vecs=np.linalg.eigh(a.conj().transpose(0,2,1)@a)
        spectral[name]=(np.sqrt(np.maximum(vals,0.)),vecs)
    initial={"node":np.ones(2)/np.sqrt(2),"face":(1/kappa)/np.linalg.norm(1/kappa)}
    return {"calibration":samples,"gain_sent_to_faces":gain,
            "finite_loading_columns":finite_loading(p),
            "long_wave_face_over_node_delay_columns":samples["columns"]["exact_check_gain"]/gain,
            "long_wave_face_over_node_delay_if_sample_rearranged_rows":samples["rows"]["exact_check_gain"]/gain,
            "arrival_packets":[calculate_packet(p,c,w,gain,spectral,initial) for c,w in p["packets"]]}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(np.ndarray,list,tuple)):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),11)
    return x


def check(actual,saved,field=""):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for k in actual:
            check(actual[k],saved[k],k)
    elif isinstance(actual,list):
        assert len(actual)==len(saved)
        for a,b in zip(actual,saved):
            check(a,b,field)
    elif isinstance(actual,str):
        assert actual==saved
    else:
        tolerance = 3e-6 if field in {"peak_time", "between_plane_delays", "face_over_node_delay"} else 3e-10
        assert abs(actual-saved)<tolerance, (field,actual,saved)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(run(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    target=HERE/"results.json"
    if args.check:
        check(result,json.loads(target.read_text(encoding="utf8")))
        print("3593 OK")
    else:
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
