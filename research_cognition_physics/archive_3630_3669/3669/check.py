"""One-direction calibration and a held-out change in two physical marker distances."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def step_kernel(stiffness_per_mass, time_s):
    omega = np.sqrt(stiffness_per_mass)
    return 2 * (np.sin(omega*time_s/2)/omega)**2


def width_only_example(lo, hi, acc):
    # Synthetic horizontal record. No diagonal frequency or length enters this inversion.
    dt = .10
    time = np.arange(100)*dt
    width = (acc/2)*(step_kernel(lo**2, time)+step_kernel(hi**2, time))
    single = np.diff(width)
    features = np.column_stack([single[3:-1]+single[1:-3], -single[2:-2]])
    s, p = np.linalg.lstsq(features, single[4:]+single[:-4], rcond=None)[0]
    roots = np.roots([1, -s, p-2])
    recovered = np.sort(np.arccos(roots/2)/dt)
    template = sum(step_kernel(w*w, time) for w in recovered)
    fitted_acc = 2*np.dot(template, width)/np.dot(template, template)
    assert np.max(abs(recovered-[lo,hi]))<1.e-8 and abs(fitted_acc-acc)<1.e-12
    return dict(omegas=recovered.tolist(), width_acceleration=fitted_acc)


def mesh_solution(a, m, k, h, force, extra, duration, steps):
    # Diagonals are perpendicular symmetry axes under this single-diagonal source.
    # States are changes of the two FULL marked distances and their velocities.
    original_diag = np.sqrt(2)*a
    def lengths(state):
        dx,dy = state[:2]
        change_sq = (2*original_diag*(dx+dy)+dx*dx+dy*dy)/4
        side = np.sqrt(a*a+change_sq)
        return side, change_sq/(side+a)

    def rates(state):
        dx,dy,vx,vy=state
        side,extension=lengths(state)
        common=k*extension/side
        shear_force=extra*(dx-dy)
        fx=force-h*dx-common*(original_diag+dx)-shear_force
        fy=-h*dy-common*(original_diag+dy)+shear_force
        return np.array([vx,vy,2*fx/m,2*fy/m])

    state=np.zeros(4)
    dt=duration/steps
    for _ in range(steps):
        r1=rates(state)
        r2=rates(state+dt*r1/2)
        r3=rates(state+dt*r2/2)
        r4=rates(state+dt*r3)
        state+=dt*(r1+2*r2+2*r3+r4)/6
    dx,dy,vx,vy=state
    side,extension=lengths(state)
    kinetic=m*(vx*vx+vy*vy)/4
    potential=2*k*extension**2+h*(dx*dx+dy*dy)/2+extra*(dx-dy)**2/2
    work=force*dx
    assert abs(kinetic+potential-work)<1e-15
    return dict(difference_m=dx-dy, loaded_diagonal_extension_m=dx,
                kinetic_J=kinetic, passive_elastic_J=potential, net_work_J=work)


def forecast(cfg, extra):
    cal, target = cfg["calibration"],cfg["holdout"]
    lo,hi,acc=cal["rectangle_rad_s"],cal["breathing_rad_s"],cal["initial_width_accel_m_s2"]
    m,a=cfg["node_mass_kg"],cfg["side_m"]
    t=target["clock_s"]
    k,h,F=m*lo**2/2,m*(hi**2-lo**2)/2,m*acc/2
    w2=hi**2-lo**2+4*extra/m
    nominal=acc*step_kernel(w2,t)
    freq_err=cal["shared_frequency_halfwidth_rad_s"]
    acc_err=cal["accel_halfwidth_m_s2"]
    time_err=target["clock_halfwidth_s"]
    tmin,tmax=t-time_err,t+time_err
    shear_min=(hi-freq_err)**2-(lo+freq_err)**2
    shear_max=(hi+freq_err)**2-(lo-freq_err)**2
    # Bound time and frequency derivatives of the step kernel separately.
    # |dR/dt|<=t and |dR/d(w²)|<=t^4/24.
    dw2=max(abs(shear_min-(hi**2-lo**2)), abs(shear_max-(hi**2-lo**2)))
    fit_error=acc_err*tmax**2/2 + acc*(tmax*time_err+tmax**4/24*dw2)
    assert shear_min>0 and tmin>0
    h_min=m*shear_min/2
    k_min=m*(lo-freq_err)**2/2
    k_max=m*(lo+freq_err)**2/2
    force_max=m*(acc+acc_err)/2
    side_bound=force_max/np.sqrt(k_min*h_min)
    difference_bound=3*force_max/h_min
    finite_error=(tmax**2/2)*(2*k_max/m)*side_bound/(a-side_bound)*difference_bound
    halfwidth=fit_error+finite_error+target["differential_ruler_halfwidth_m"]
    before=mesh_solution(a,m,k,h,F,extra,t,400)
    fine=mesh_solution(a,m,k,h,F,extra,t,800)
    assert abs(before["difference_m"]-fine["difference_m"])<1e-14
    assert abs(nominal-before["difference_m"]) < finite_error
    threshold=target["decision_threshold_m"]
    assert (nominal-halfwidth-threshold)*(nominal+halfwidth-threshold)>0
    release=t if nominal>threshold else target["alternate_release_s"]
    after=mesh_solution(a,m,k,h,F,extra,release,800)
    return dict(edge_k=k, diagonal_h=h, F_N=F, shear_omega= np.sqrt(w2),
                linear_prediction_um=nominal*1e6,
                calibration_and_clock_bound_um=fit_error*1e6, finite_bound_um=finite_error*1e6,
                reading_band_um=[(nominal-halfwidth)*1e6,(nominal+halfwidth)*1e6],
                exact_prediction_um=fine["difference_m"]*1e6, trigger_release_s=release,
                release=after, initial_work_J=cfg["source"]["store_gap_J"],
                return_to_work_store_J=cfg["source"]["store_gap_J"]-after["net_work_J"])


def compute(cfg):
    cal=cfg["calibration"]
    base=forecast(cfg,0.)
    other=forecast(cfg,cfg["alternative"]["differential_stiffness_N_m"])
    assert other["reading_band_um"][1]<60<base["reading_band_um"][0]
    return dict(horizontal_inversion=width_only_example(cal["rectangle_rad_s"],
                cal["breathing_rad_s"],cal["initial_width_accel_m_s2"]),
                bare=base, loaded=other)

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
    output = HERE / "results.json"
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
