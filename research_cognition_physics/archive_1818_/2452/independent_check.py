"""Two thermal patches, one moving area and one finite receiving calorimeter."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


PARAM = dict(C=1.0, K=1.0, M=1.0, T0=1.0, lam=2.0, G=0.1,
             damping=0.1, Cb=10.0, absorbed=0.05)
WINDOWS = ((0, 0.5), (1, 1.75))
TARGET = Path(__file__).with_name("independent_results.json")


def run(g, side, steps_per_time):
    C, K, M, T0, lam, G, damping, Cb, E = PARAM.values()
    dt = 1 / steps_per_time
    y = np.array([0., 0., T0 + E/C, T0, side*E/C, 0., 0., 0.])

    def rates(y):
        x, v, T, Tb, D = y[:5]
        left, right = T + D, T - D
        q1, q2 = G/2 * (left - Tb), G/2 * (right - Tb)
        irreversible = (q1*(1/Tb-1/left) + q2*(1/Tb-1/right)
                        + g*(left-right)**2/(left*right)
                        + damping*v*v/2*(1/left+1/right))
        return np.array([v, (lam*(T-T0)-damping*v-K*x)/M,
                         (-q1-q2+damping*v*v-lam*T*v)/C, (q1+q2)/Cb,
                         -(G+4*g+lam*v)*D/C, q1, q2, irreversible])

    def entropy(state):
        x, _, T, Tb, D = state[:5]
        return C/2*math.log((T*T-D*D)/T0**2)+lam*x+Cb*math.log(Tb/T0)

    initial_entropy = entropy(y)
    frames = {0: y.copy()}
    errors = np.zeros(4)
    for k in range(round(1.75*steps_per_time)):
        a = rates(y)
        b = rates(y + dt*a/2)
        c = rates(y + dt*b/2)
        d = rates(y + dt*c)
        y += dt*(a+2*b+2*c+d)/6
        t = (k+1)*dt
        x, v, T, Tb, D, q1, q2, s = y
        assert min(T+D, T-D, Tb) > 0 and s >= 0
        exact_D = side*E/C * math.exp(-((G+4*g)*t+lam*x)/C)
        energy = C*(T-T0)+lam*T0*x+K*x*x/2+M*v*v/2+Cb*(Tb-T0)
        errors = np.maximum(errors, np.abs([D-exact_D, energy-E,
                                            entropy(y)-initial_entropy-s,
                                            q1+q2-Cb*(Tb-T0)]))
        if t in (0.5, 1., 1.75):
            frames[t] = y.copy()
    assert max(errors) < 1e-11
    return frames


def clean(x):
    return round(float(x), 10)


def results():
    rows = []
    reference = None
    for g in (0., 0.2):
        plus = run(g, 1, 1024)
        minus = run(g, -1, 1024)
        finer = run(g, 1, 2048)
        if reference is None:
            reference = plus
        for t in plus:
            assert max(abs(plus[t]-finer[t])) < 1e-11
            assert max(abs(plus[t][:4]-reference[t][:4])) < 1e-12
            assert max(abs(plus[t][:4]-minus[t][:4])) < 1e-12
        x, _, T, Tb, D = plus[1.75][:5]
        P = PARAM
        recovered = ((P["C"]*math.log(P["absorbed"]/(P["C"]*abs(D)))
                      - P["lam"]*x)/1.75-P["G"])/4
        assert abs(recovered-g) < 1e-12
        windows = []
        for a, b in WINDOWS:
            p, m = plus[b]-plus[a], minus[b]-minus[a]
            assert abs(p[5]-m[6]) < 1e-13 and abs(p[6]-m[5]) < 1e-13
            amplitude = p[5]-m[5]
            assert amplitude > 0
            windows.append(dict(t=[a,b], Q_total=clean(p[5]+p[6]),
                                Q1_if_patch1=clean(p[5]), Q1_if_patch2=clean(m[5]),
                                covariance_contrast_per_pabs_pdark=clean(-amplitude)))
        rows.append(dict(interpatch_g=g, at_1_75=dict(x=clean(x), T=clean(T),
                         Tb=clean(Tb), D_plus=clean(D), g_from_one_read=clean(recovered),
                         S_two_minus_lumped=clean(P["C"]/2*math.log1p(-(D/T)**2))),
                         windows=windows))
    return dict(parameters=PARAM, branch="one absorbed photon of known energy",
                tolerance="RK4 1024/2048 steps per time and conservation errors <1e-11",
                models=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = results()
    raw = (json.dumps(payload, ensure_ascii=False, indent=2)+"\n").encode()
    if args.check:
        assert json.loads(TARGET.read_text(encoding="utf-8")) == payload
    else:
        TARGET.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
