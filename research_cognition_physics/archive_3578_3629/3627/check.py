import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

EYE = np.eye(2)

def delay(freq, times):
    positive = np.diag(np.exp(1j*freq*np.array(times)))
    return np.block([[positive, 0*EYE],[0*EYE,positive.conj()]])

def mismatch(r):
    c,s = np.diag(np.cosh(r)),np.diag(np.sinh(r))
    return np.block([[c,s],[s,c]])

def rotate(angle):
    c,s = np.cos(angle),np.sin(angle)
    u = np.array([[c,-s],[s,c]])
    return np.kron(EYE,u)

def blocks(m):
    return m[:2,:2],m[:2,2:],m[2:,:2],m[2:,2:]

def scattering(t):
    a,b,c,d=blocks(t)
    inv=np.linalg.inv(d)
    return np.block([[-inv@c,inv],[a-b@inv@c,b@inv]])

def transfer(s):
    a,b,c,d=blocks(s)
    inv=np.linalg.inv(b)
    return np.block([[c-d@inv@a,d@inv],[-inv@a,inv]])

def cascade(left,right):
    # Eliminate the two oppositely travelling amplitudes at the shared junction.
    a,b,c,d=blocks(left)
    e,f,g,h=blocks(right)
    between=np.linalg.solve(EYE-d@e,np.hstack([c,d@f]))
    y,z=between[:,:2],between[:,2:]
    return np.block([[a+b@e@y,b@(f+e@z)],[g@y,h+g@z]])

def apparatus(w,cfg):
    eta=np.array(cfg["layer_mismatch"])
    cell = mismatch(-eta)@delay(w,cfg["times_b"])@mismatch(eta)@delay(w,cfg["times_a"])
    heads=[]
    for a in cfg["heads"]:
        left=mismatch(a["in_mismatch"])@rotate(a["in_angle"])@delay(w,a["in_delays"])
        right=delay(w,a["out_delays"])@rotate(a["out_angle"])@mismatch(a["out_mismatch"])
        heads.append((scattering(left),scattering(right)))
    return scattering(cell),heads

def reading(cell,h1,h2,n):
    s=h1
    for _ in range(n):
        s=cascade(s,cell)
    return cascade(s,h2)

def compute(cfg):
    freq=2*np.pi*np.fft.fftfreq(cfg["time_bins"])
    n=cfg["unmeasured_cells"]
    pure=np.array([1,1j])/np.sqrt(2)
    errors=[]
    through,reflected,baseline=([] for _ in range(3))
    for w in freq:
        cell,heads=apparatus(w,cfg)
        a,b=heads[0]
        u,v=heads[1]
        cal0=transfer(reading(cell,a,b,0))
        cal1=transfer(reading(cell,a,b,1))
        b0=transfer(reading(cell,a,v,0))
        a0=transfer(reading(cell,u,b,0))
        mid=np.linalg.matrix_power(cal1@np.linalg.inv(cal0),n)@cal0
        blind=b0@np.linalg.solve(cal0,mid)@np.linalg.solve(cal0,a0)
        forecast=scattering(blind)
        actual=reading(cell,u,v,n)
        errors.append(np.max(abs(actual-forecast)))
        np.testing.assert_allclose(actual.conj().T@actual,np.eye(4),atol=3e-11)
        reference=reading(cell,a,b,n)
        through.append(actual[2:,:2]@pure)
        reflected.append(actual[:2,:2]@pure)
        baseline.append(reference[2:,:2]@pure)
    assert max(errors)<1e-8
    envelope=np.exp(-(freq-cfg["carrier"])**2/(4*cfg["width"]**2)+1j*freq*cfg["pulse_at"])
    envelope /= np.linalg.norm(envelope)
    times=np.arange(len(freq))
    samples=[]
    for field in (baseline,through,reflected):
        amplitude=envelope[:,None]*np.array(field)
        photon_energy=cfg["carrier_offset_pi"]*np.pi+freq
        energy_share=np.sum(photon_energy[:,None]*abs(amplitude)**2)/np.sum(photon_energy*abs(envelope)**2)
        series=np.fft.fft(envelope[:,None]*np.array(field),axis=0,norm="ortho")
        p=abs(series)**2
        total=p.sum()
        per=p.sum(axis=1)
        samples.append(dict(photon_probability=total,energy_fraction=energy_share,centroid=np.sum(times*per)/total,
                            early_window_probability=per[times<cfg["window_end"]].sum(),
                            analyzer_first_fraction=p[:,0].sum()/total))
    for key in ("photon_probability","energy_fraction"):
        np.testing.assert_allclose(samples[1][key]+samples[2][key],1.,atol=1e-12)
    # In the propagating band, continuously label the positive Bloch phases near the carrier.
    def phases(w):
        cell,heads=apparatus(w,cfg)
        a,b=heads[0]
        t0,t1=(transfer(reading(cell,a,b,i)) for i in (0,1))
        phase=np.angle(np.linalg.eigvals(t1@np.linalg.inv(t0)))
        positive=np.sort(phase[phase>0])
        assert positive.size==2
        return positive
    h=1e-5
    slope=(phases(cfg["carrier"]+h)-phases(cfg["carrier"]-h))/(2*h)
    u,v=np.array(cfg["times_a"]),np.array(cfg["times_b"])
    w=cfg["carrier"]
    z=np.cosh(2*np.array(cfg["layer_mismatch"]))
    cu,cv,su,sv=np.cos(w*u),np.cos(w*v),np.sin(w*u),np.sin(w*v)
    q=np.arccos(cu*cv-z*su*sv)
    deriv=(u*su*cv+v*cu*sv+z*(u*cu*sv+v*su*cv))/np.sin(q)
    np.testing.assert_allclose(slope,deriv,rtol=1e-8)
    return dict(max_complex_prediction_error=max(errors),bloch_delays=slope.tolist(),
                phase_advance=q.tolist(),reference_transmission=samples[0],
                crossed_transmission=samples[1],crossed_reflection=samples[2])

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
