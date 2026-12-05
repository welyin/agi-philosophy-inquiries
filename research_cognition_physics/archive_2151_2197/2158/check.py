"""A stationary spin-two material source in a cubic box, compared with scalar daughters."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def r(x):
    return float(format(float(x),'.8g'))


def tensors():
    eye = np.eye(3)
    out = [np.diag([1,-1,0])/math.sqrt(2), np.diag([1,1,-2])/math.sqrt(6)]
    for a,b in itertools.combinations(eye,2):
        out.append((np.outer(a,b)+np.outer(b,a))/math.sqrt(2))
    out = np.array(out)
    assert np.allclose(out.reshape(5,9) @ out.reshape(5,9).T,np.eye(5))
    return out


def model(light, heavy, k, g, max_shell):
    pol = tensors()
    limit = math.isqrt(max_shell)
    modes = [(0,0,0)]
    for n in itertools.product(range(-limit,limit+1),repeat=3):
        if sum(x*x for x in n)>max_shell or n<=(0,0,0):
            continue
        modes.append(n)
    volume = (2*math.pi/k)**3
    vertex = np.zeros((len(modes),5))
    det = []
    for row,n in enumerate(modes):
        p = k*np.array(n)
        w = math.sqrt(light**2+np.dot(p,p))
        det.append(2*w-heavy)
        vertex[row] = (g*np.einsum('i,bij,j->b',p,pol,p)
                       /(w*math.sqrt(8*heavy*volume*(1+int(n==(0,0,0))))))
    h = np.diag([0.]*5+det)
    h[5:,:5] = vertex
    h[:5,5:] = vertex.T
    ports = [5+modes.index(n) for n in [(1,0,0),(0,1,0),(0,0,1)]]
    return h,ports,volume,modes


def run():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = json.loads((HERE.parent/'../archive_1855_1892/1867/results.json').read_bytes())
    limits = json.loads((HERE.parent/'2151/results.json').read_bytes())['mass_light']
    assert limits==old['enclosed']['outer_mass']
    light = old['mass_benchmark']
    heavy = math.sqrt(light**2+3)
    k = math.sqrt(heavy**2/4-light**2)
    g = cfg['coupling_inverse_mass']
    h,ports,vol,modes = model(light,heavy,k,g,cfg['max_index_norm_squared'])
    initial = []
    for sign in (1,-1):
        a = np.array(cfg['first_transverse_direction'])/math.sqrt(6)
        b = np.array(cfg['second_transverse_direction'])/math.sqrt(2)
        d = (a+1j*sign*b)/math.sqrt(2)
        eps = np.outer(d,d)
        initial.append(np.einsum('bij,ij->b',tensors(),eps))
    code = np.array(initial).T
    assert np.allclose(code.conj().T@code,np.eye(2))
    diag_projection = code[:2].conj().T@code[:2]
    assert np.allclose(diag_projection,np.eye(2)/3)
    pol_code = np.zeros((len(h),2),complex)
    pol_code[:5]=code
    phase = np.exp(2j*math.pi/3)
    f = np.array([[1,1],[phase**2,phase],[phase,phase**2]])/math.sqrt(3)
    assert np.allclose(f.conj().T@f,np.eye(2))
    ge = g*k*k/((heavy/2)*math.sqrt(8*heavy*vol))
    assert np.allclose(h[ports,:]@pol_code,ge*f/math.sqrt(3),atol=1e-16)
    times = [math.pi/(4*ge),math.pi/(2*ge)]
    eigen, vec = np.linalg.eigh(h)
    probabilities=[]
    for duration in times:
        u = (vec*np.exp(-1j*eigen*duration))@vec.T
        assert np.max(abs(u.conj().T@u-np.eye(len(h))))<5e-13
        forward = u[ports,:]@pol_code
        c = np.vdot(f,forward)/2
        assert np.max(abs(forward-c*f))<2e-10
        inverse = pol_code.conj().T@u[:,ports]
        assert np.max(abs(inverse-c*f.conj().T))<2e-10
        eta = abs(c)**2
        assert eta<=1/3+1e-12
        kmap = inverse@forward
        assert np.allclose(kmap,c*c*np.eye(2),atol=1e-10)
        kraus = [np.outer(inverse[:,i],forward[i,:]) for i in range(3)]
        accept = sum(np.trace(mat.conj().T@mat).real/2 for mat in kraus)
        bell = sum(abs(np.trace(mat))**2/4 for mat in kraus)
        assert np.isclose(accept,2*eta**2/3) and np.isclose(bell/accept,.5)
        remaining = float(np.sum(abs((u@pol_code)[:5,0])**2))
        other = sum(abs(z)**2 for j,z in enumerate((u@pol_code)[:,0]) if j>=5 and j not in ports)
        assert abs(eta+remaining+other-1)<2e-10
        initial_bare=0.
        final = u@pol_code[:,0]
        switch = np.dot(abs(final)**2,np.diag(h))-initial_bare
        probabilities.append(dict(duration=r(duration),parent_population=r(remaining),
                                  collected_first_shell=r(eta),other_pair_shells=r(other),
                                  switch_mean_bare_work=r(switch),
                                  true_pair_double_return_to_initial_spin_code=r(eta**2),
                                  open_axis_page_double_return=r(accept),leaked_return_Bell=r(bell/accept)))
    tests=[]
    for q in (np.array([1,0]),np.array([1,1])/math.sqrt(2),np.array([1,-1])/math.sqrt(2)):
        tests.append([r(abs(x)**2) for x in f@q])
    # Trace out one daughter, then reconstruct its best known code state at each axis.
    local_kraus = []
    for row in f:
        vecout = row.conj()/np.linalg.norm(row)
        local_kraus.append(np.outer(vecout,row))
    fe = sum(abs(np.trace(kr))**2 for kr in local_kraus)/4
    assert np.isclose(fe,.5)
    # After Fourier measurement on B, each conditional map on A is an isometry / sqrt(3).
    for l in range(3):
        kmap = np.diag([phase**(-l*j) for j in range(3)])@f/math.sqrt(3)
        assert np.allclose(kmap.conj().T@kmap,np.eye(2)/3)
    def width(mm):
        MM = math.sqrt(mm*mm+3)
        qq = math.sqrt(MM**2/4-mm**2)
        return g*g*qq**5/(120*math.pi*MM**2)
    # Independent sphere integration of |eps : nn|^2 = sin(theta)^4/4.
    nodes, weights=np.polynomial.legendre.leggauss(24)
    angular = 2*math.pi*np.dot(weights,(1-nodes**2)**2/4)
    assert np.isclose(angular,8*math.pi/15)
    assert np.isclose(width(light),g*g*k**5*angular/(64*math.pi**2*heavy**2),atol=1e-18)
    return dict(mass=r(heavy),light_mass=r(light),central_k=r(k),side=r(2*math.pi/k),
                volume=r(vol),parent_states=5,unordered_light_pairs=len(modes),total_dimension=len(h),
                coupling_to_normalized_diagonal_spin=r(ge), diagonal_code_fraction=r(diag_projection[0,0].real),
                conditional_xyz_for_plus_helicity_even_and_odd_superposition=tests,
                conditional_optimal_single_daughter_entanglement_fidelity=r(fe),
                two_daughter_Fourier_assistance_each_message_probability=r(1/3),
                thresholds=dict(continuum_width_central=r(width(light)),width_central_coupling_mass_endpoints=[
                    r(width(v)) for v in limits],exact_threshold_width=0,identical_zero_mode_coupling=0),
                finite_times=probabilities)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    raw = (json.dumps(run(),ensure_ascii=False,indent=2)+'\n').encode()
    target = HERE/'results.json'
    if args.check:
        assert raw==target.read_bytes(),'2158 results differ'
    else:
        target.write_bytes(raw)
    print('2158 '+hashlib.sha256(raw).hexdigest()[:12])
