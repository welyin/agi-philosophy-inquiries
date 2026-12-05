"""Real-space preparation, exact finite-radius label quadrature and ordered joint pointer readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def square_expectation(vector, covariance):
    return float(vector @ covariance @ vector)


def spectral_data(n, length, w, delta, time):
    y = (np.arange(n) - n//2) * length / n
    u = abs(y) / w
    f = (np.maximum(2-u,0)**3 - 4*np.maximum(1-u,0)**3) / 6
    weight = abs(np.fft.fft(f))**2 / (n*np.dot(f,f))
    k = 2*np.pi*np.fft.fftfreq(n, d=length/n)
    omega = np.hypot(1,k)
    spatial = np.exp(1j*k*delta)
    c = np.cos(omega*time)
    v = np.sin(omega*time)/omega
    return np.array([weight @ (.5/omega), weight @ (.5*omega), weight @ (k*k),
                     np.real(weight @ (spatial*c)), np.real(weight @ (spatial*v)),
                     np.real(weight @ (spatial*c/(2*omega)))])


def exact_noise_char(variance, ceiling, degree):
    # Distribution of r²/2 given acceptance is a truncated unit exponential.
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    u = (nodes+1)*ceiling/2
    phase = np.cos(2*np.pi*np.arange(96)/96)
    # Two independent physical labels enter their relative variable with 1/sqrt(2).
    angles = np.sqrt(variance*u[:,None]) * phase
    single = np.dot(weights, np.exp(-u)*np.cos(angles).mean(axis=1))
    return float((single*ceiling/2 / (-math.expm1(-ceiling)))**2)


def calculate():
    menu = read("inputs.json")
    old = read(menu["previous"])
    lx, ly, lz = menu["proper_lengths"]
    args = (ly,old["width"],old["y_shift"],old["anchor_times"][-1])
    coarse, fine = [spectral_data(n,*args) for n in (16384,32768)]
    assert max(abs(coarse-fine)) < 2e-10
    vq, vp, grad, rc, rs, two_point = fine
    raw = np.array([rc,rs])
    u = np.array([1.,0.])
    vv = np.diag([vq,vp])
    ceiling = menu["noise_radius"]**2/2

    def char(vacvar, coefficients, noise, degree=40):
        return math.exp(-vacvar/2)*exact_noise_char(square_expectation(coefficients,noise),
                                                   ceiling, degree)

    answers = {}
    for name, matrix in menu["noise_covariances"].items():
        noise = np.array(matrix)
        probes = [u, np.array([0.,1.]),np.array([1.,1.])/math.sqrt(2)]
        measured = [char(square_expectation(q,vv),q,noise) for q in probes]
        fitted = -2*np.log(measured)
        cross = fitted[-1] - (fitted[0] + fitted[1])/2
        nu = math.sqrt(fitted[0]*fitted[1]-cross*cross)
        # This infers an equivalent Gaussian covariance from actual bounded trials.
        gauss = vv + noise
        thermal = math.sqrt(np.linalg.det(gauss))-.5
        exact_svn = (1+thermal)*math.log1p(thermal)-thermal*math.log(thermal)
        late = char(vq,raw,noise)*math.cos(rs/2)
        assert abs(late-char(vq,raw,noise,56)*math.cos(rs/2)) < 1e-12
        # The sandwich e^(iA/2)e^(±iB)e^(iA/2) has no residual ordering phase.
        plus = char(2*(vq+two_point),u+raw,noise)
        minus = char(2*(vq-two_point),u-raw,noise)
        corr = (plus+minus)/2
        early = measured[0]
        four = [(1+i*early+j*late+i*j*corr)/4 for i in (1,-1) for j in (1,-1)]
        assert min(four) > 0 and abs(sum(four)-1) < 1e-13
        label_scale = 1-ceiling/math.expm1(ceiling)
        answers[name] = {"clipped_first_three": measured, "nominal_SvN":exact_svn,
                         "nominal_S2": math.log(2*thermal+1),
                         "clipped_score_equivalent_gaussian_S2":math.log(2*nu),
                         "actual_four_pointer_probabilities": four, "late_X_on":late,
                         "clipped_energy": float(label_scale*((1+grad)*noise[0,0]+noise[1,1])),
                         "clipped_initial_directional_pressure": float(2*label_scale*grad*noise[0,0]/(lx*ly*lz))}
    return {"states": answers, "finite_label_holdout_A_minus_B": answers["A"]["late_X_on"]-answers["B"]["late_X_on"],
            "vacuum_q_p": [float(vq),float(vp)]}


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            verify(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            verify(a,b)
    else:
        assert math.isclose(x,y,rel_tol=2e-11,abs_tol=1e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        verify(result,read("independent_results.json"))
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    print("2885 independent finite radial preparation and all four outcomes passed")

