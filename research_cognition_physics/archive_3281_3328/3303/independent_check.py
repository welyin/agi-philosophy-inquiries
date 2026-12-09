"""Shoot the forced periodic lunar Hill orbit and its endpoint-constrained variational response."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def periodic_response(m,steps):
    def derivative(state):
        x,y,vx,vy=state[:,0]
        r=np.array([x,y])
        inv3=(x*x+y*y)**(-1.5)
        drift=(3*m*m*x-inv3*x+2*m*vy,-inv3*y-2*m*vx)
        out=np.empty_like(state)
        out[:2]=state[2:]
        out[2:,0]=drift
        tidal=np.diag([3*m*m,0.])-np.eye(2)*inv3+3*inv3**(5/3)*np.outer(r,r)
        out[2:,1:]=tidal@state[:2,1:]
        out[2,1:]+=2*m*state[3,1:]
        out[3,1:]-=2*m*state[2,1:]
        out[2,3]+=1  # derivative with respect to a constant, sunward anomalous acceleration
        return out

    def integrate(initial,count,sample=False):
        state=np.zeros((4,4))
        state[[0,3],0]=initial
        state[0,1]=state[3,2]=1
        h=np.pi/steps
        history=[]
        for _ in range(count):
            if sample:
                history.append(state.copy())
            a=derivative(state)
            b=derivative(state+h*a/2)
            c=derivative(state+h*b/2)
            d=derivative(state+h*c)
            state+=h*(a+2*b+2*c+d)/6
        return state,history

    initial=np.full(2,(1+m)**(-2/3))
    for _ in range(10):
        end,_=integrate(initial,steps)
        constraints=end[[1,2]]
        if max(abs(constraints[:,0]))<2e-12:
            break
        initial-=np.linalg.solve(constraints[:,1:3],constraints[:,0])
    assert max(abs(constraints[:,0]))<2e-12
    initial_response=-np.linalg.solve(constraints[:,1:3],constraints[:,3])
    end,hist=integrate(initial,2*steps,True)
    np.testing.assert_allclose(end[:,0], [initial[0],0,0,initial[1]],atol=5e-8)
    states=np.stack(hist)
    response=states[:,:2,3]+states[:,:2,1:3]@initial_response
    pos=states[:,:2,0]
    radial=(pos*response).sum(axis=1)/np.linalg.norm(pos,axis=1)
    phase=np.arange(2*steps)*np.pi/steps
    return [2*np.mean(radial*np.cos(h*phase)) for h in (1,2,3,5)]


def compute(cfg):
    w=2*np.pi/(86400*cfg["synodic_days"])
    m=cfg["synodic_days"]/cfg["sidereal_year_days"]
    # Circular barycentric approximation g_sun=a_sun*(m*w)^2; length scale cancels.
    conversion=cfg["astronomical_unit_m"]*m*m*cfg["moon_minus_earth_self_energy_fraction"]
    coarse,fine=[np.array(periodic_response(m,n))*conversion for n in cfg["half_orbit_steps"]]
    err=float(max(abs(coarse-fine)))
    assert err<3e-5 and abs(fine[0]-cfg["reference_synodic_m_per_eta"])<.03
    assert abs(fine[1])<1e-7 and w>0
    no_tide=conversion*(1+2*(1+m))/((1+m)**2-1)
    return {"hill_frequency_ratio":round(m,10),"nominal_synodic_m_per_eta":round(float(fine[0]),7),
            "harmonic_2_3_5_metres_per_eta":[round(float(x),7) for x in fine[1:]],
            "no_solar_gradient_control_metres_per_eta":round(float(no_tide),7),
            "finite_grid_change_metres_per_eta":round(err,9),
            "range_mm_for_fractional_acceleration_1e-13":round(float(fine[0])*1e-10/cfg["moon_minus_earth_self_energy_fraction"],7)}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    out=compute(json.loads((HERE/"independent_inputs.json").read_bytes()))
    if ap.parse_args().check:
        assert out==json.loads(path.read_bytes())
        print("3303 periodic Earth-Moon response and synodic harmonics verified")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
