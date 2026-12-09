import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def modes(lengths, cells, Z):
    g=lengths*np.exp((1-lengths**2)/2)
    U=Z/g**2
    k=np.stack(np.meshgrid(*[2*np.pi*np.fft.fftfreq(n) for n in cells],indexing="ij"),-1).reshape(-1,3)[1:]
    half=np.sin(k/2)
    b=2*g*half
    w=np.linalg.norm(b,axis=1)
    unit=b/w[:,None]
    D=U/(2*np.prod(cells))*np.sum((1-unit**2)/w[:,None],axis=0)
    return g,U,half,w,unit,D

def compute(spec):
    source=json.loads((HERE/spec["links_source"]).read_bytes())
    config=json.loads((HERE/spec["box_source"]).read_bytes())
    lengths=config["equilibrium_bond"]*np.array(config["axis_stretches"])
    cells=spec["cells"]; axes=np.array([1.,-1.,0.]); q=spec["charge"]; scale=spec["amplitude"]
    Z=source["impedance"]
    def family(strain):
        g,U,half,w,unit,D=modes(lengths*np.exp(axes*strain),cells,Z)
        J=scale*g**2*np.exp(q*q*D/2)
        return g,U,half,w,unit,D,J
    g,U,half,w,unit,D,J=family(0)
    distort=np.array(spec["perturbation"])
    def emission(Jtest):
        elastic=Jtest*np.exp(-q*q*D/2)
        bare=half*(elastic*np.sqrt(U))
        proj=bare-unit*np.sum(unit*bare,axis=1)[:,None]
        per_mode=(2*q)**2*np.sum(proj**2,axis=1)/(2*np.prod(cells)*w)
        return dict(short_time_probability_coefficient=float(sum(per_mode)),elastic_hops=elastic.tolist(),
                    curvature_to_optical=(2*elastic/g**2).tolist())
    step=spec["strain_step"]
    plus=family(step); minus=family(-step)
    def centered(p,m):
        return (p-m)/(2*step)
    log_wave=2*(1-lengths**2)*axes
    log_var=centered(plus[-2],minus[-2])*q**2/2
    log_J=log_wave+log_var
    np.testing.assert_allclose(centered(np.log(plus[-1]),np.log(minus[-1])),log_J,atol=1e-7)
    k_axis=2*np.pi/np.array(cells)
    angular=1-np.cos(k_axis)
    free=2*(J*np.exp(-q*q*D/2))*angular
    energy=min(free[:2])/2
    mix=np.array([energy/free[0],energy/free[1]])
    def signed_work(hops,variance):
        increments=2*mix*hops[:2]*np.exp(-q*q*variance[:2]/2)*angular[:2]
        return increments[0]-increments[1]
    eq_slope=centered(signed_work(plus[-1],plus[-2]),signed_work(minus[-1],minus[-2]))
    force=-centered(signed_work(plus[-1],D),signed_work(minus[-1],D))
    predicted=energy*(log_wave[0]-log_wave[1])
    np.testing.assert_allclose(eq_slope,predicted,atol=1e-8)
    np.testing.assert_allclose(force,-energy*(log_J[0]-log_J[1]),atol=1e-8)
    good=emission(J); bad=emission(J*distort)
    assert good["short_time_probability_coefficient"] < 1e-28 and bad["short_time_probability_coefficient"]>1e-7
    return dict(cells=cells,gamma=g.tolist(),D=D.tolist(),registered_hops=J.tolist(),
                matched=good,changed_x_bond=bad,elastic_increment=energy,momentum_mixture=mix.tolist(),
                dlog_elastic_ratio_xy=log_wave[0]-log_wave[1],dlog_bare_ratio_xy=log_J[0]-log_J[1],
                reprepared_exchange_work_slope=eq_slope,instantaneous_clamp_force_difference=force,
                fixed_preparation_force_for_constant_bare_hops=0.)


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
