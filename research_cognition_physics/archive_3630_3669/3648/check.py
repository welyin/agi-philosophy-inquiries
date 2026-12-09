import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def spectrum_blocks(level, initial_k, flux, cfg):
    # In a fixed quarter-turn sector k is determined by the mechanical occupation.
    pairs = [(p,total-p) for total in range(level+1) for p in range(total+1)]
    index = {pair:i for i,pair in enumerate(pairs)}
    ideal = 2*cfg["hopping"]
    omega = np.sqrt(cfg["empty_frequency"]**2+cfg["spring"]/cfg["mass"])
    x0 = np.sqrt(1/(2*cfg["mass"]*omega))
    coupling = cfg["spring"]*cfg["radius"]*x0/np.sqrt(2)
    n = np.array([p+m for p,m in pairs])
    l = np.array([p-m for p,m in pairs])
    matter = -ideal*np.cos(flux/4 - ((initial_k-l)%4)*np.pi/2)
    h = np.diag(n*omega+matter)
    boundary = np.zeros((level+2,len(pairs)))
    for i,(p,m) in enumerate(pairs):
        for out,amp in [((p+1,m),np.sqrt(p+1)),((p,m+1),np.sqrt(m+1))]:
            if sum(out)<=level:
                j = index[out]
                h[i,j] = h[j,i] = -coupling*amp
            else:
                boundary[out[0],i] = -coupling*amp
    return h,boundary,matter,n*omega,l,pairs


def direct_lab(cfg, flux, time):
    # No symmetry reduction. Coordinates and sites are laboratory Cartesian ones.
    pairs = [(x,total-x) for total in range(9) for x in range(total+1)]
    ix = {pair:i for i,pair in enumerate(pairs)}
    size = len(ix)
    position = [np.zeros((size,size)) for _ in range(2)]
    for i,(x,y) in enumerate(pairs):
        for axis,out,scale in [(0,(x+1,y),np.sqrt(x+1)),(1,(x,y+1),np.sqrt(y+1))]:
            if out in ix:
                position[axis][i,ix[out]] = position[axis][ix[out],i] = scale
    shift = np.roll(np.eye(4),1,axis=0)
    ring = -cfg["hopping"]*(np.exp(1j*flux/4)*shift+np.exp(-1j*flux/4)*shift.T)
    omega = np.sqrt(cfg["empty_frequency"]**2+cfg["spring"]/cfg["mass"])
    scale = cfg["spring"]*cfg["radius"]/np.sqrt(2*cfg["mass"]*omega)
    theta = np.arange(4)*np.pi/2
    h = np.kron(ring,np.eye(size))+np.kron(np.eye(4),np.diag([omega*sum(v) for v in pairs]))
    for coords,q in zip([np.cos(theta),np.sin(theta)],position):
        h -= scale*np.kron(np.diag(coords),q)
    ev,u = np.linalg.eigh(h)
    output = np.zeros((2,2),complex)
    for col,k in enumerate((1,-1)):
        state = np.kron(np.exp(1j*k*theta)/2,np.eye(size)[0])
        final = (u@(np.exp(-1j*time*ev)*(u.conj().T@state))).reshape(4,size)
        uniform=final.sum(axis=0)/2
        output[:,col]=[(uniform[ix[(1,0)]]-1j*sense*uniform[ix[(0,1)]])/np.sqrt(2)
                        for sense in (1,-1)]
    return output


def compute(cfg):
    from math import pi
    level = cfg["cutoff"]
    omega = np.sqrt(cfg["empty_frequency"]**2+cfg["spring"]/cfg["mass"])
    x0 = np.sqrt(1/(2*cfg["mass"]*omega))
    amplitude = cfg["spring"]*cfg["radius"]*x0/np.sqrt(2)
    ref_time = pi/(2*amplitude)
    rows = []
    for flux in cfg["fluxes"]:
        per_branch=[]
        for k in (1,-1):
            h,leak,em,eo,angular,pairs = spectrum_blocks(level,k,flux,cfg)
            ev,u=np.linalg.eigh(h)
            boundary_norm=(np.linalg.norm(leak@u,axis=0)+np.linalg.norm(h@u-u*ev,axis=0))@abs(u[0])
            initial_error=np.linalg.norm(u@u[0]-np.eye(len(h))[0])
            a=[];b=[]
            for factor in cfg["relative_windows"]:
                t=factor*ref_time
                state=u@(np.exp(-1j*t*ev)*u[0])
                probs=abs(state)**2
                dst=pairs.index((1,0) if k==1 else (0,1))
                a.append(state[dst])
                delta_m=probs@em-em[0]
                delta_s=probs@eo
                inter=np.vdot(state,(h-np.diag(em+eo))@state).real
                np.testing.assert_allclose(delta_m+delta_s+inter,0,atol=2e-12)
                b.append(dict(t=t,one_quantum_k0=probs[dst],mechanical_L=probs@angular,
                              source_gain=delta_s,material_change=delta_m,interaction_change=inter,
                              state_error_bound=initial_error+t*boundary_norm))
            per_branch.append((np.array(a),b))
        zp,zm = per_branch[0][0],per_branch[1][0]
        if flux==0.:
            np.testing.assert_allclose(zp,zm,atol=1.e-10)
        lab = direct_lab(cfg,flux,ref_time)
        reference_index = cfg["relative_windows"].index(1.)
        discrepancy = np.linalg.norm(lab-np.diag([zp[reference_index],zm[reference_index]]),2)
        assert discrepancy<1e-8
        success=(abs(zp)**2+abs(zm)**2)/2
        fidelity=abs(zp+zm)**2/(4*success)
        best=(abs(zp)+abs(zm))**2/(4*success)
        rows.append(dict(flux=flux,lab_comparison_operator_error=discrepancy,right_input=per_branch[0][1],left_input=per_branch[1][1],
                         bell_success=success.tolist(),conditional_bell_fidelity=fidelity.tolist(),
                         corrected_fidelity=best.tolist()))
    return dict(loaded_frequency=omega,force_line=amplitude,
                resonant_clock_window=ref_time,source_mass=cfg["mass"],samples=rows)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
