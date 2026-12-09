"""Radial and three-distance variational calculation for the two helium isotopes."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8-sig'))
CONST = DATA['constants']
CAL = DATA['calibration']
NUM = DATA['numerics']
KIN = CONST['hbar2_over_m4_kB_A2_K']
MASS_RATIO = CONST['m4_over_m3']


def whitener(metric):
    values, vectors = np.linalg.eigh(metric)
    keep = values > NUM['metric_cutoff'] * values[-1]
    return vectors[:, keep] / np.sqrt(values[keep])


def root(func, low, high):
    flo = func(low)
    assert flo * func(high) <= 0, (low, high, flo, func(high))
    for _ in range(46):
        mid = (low + high) / 2
        if flo * func(mid) <= 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2


class Pair:
    def __init__(self):
        widths = np.geomspace(*NUM['dimer_width_range_A'], NUM['dimer_size'])
        a = widths ** -2
        self.var = 1 / (a[:, None] + a)
        self.s = (2 * np.sqrt(a[:, None] * a) * self.var) ** 1.5
        self.t = self.s * 3 * KIN * a[:, None] * a * self.var
        self.w = whitener(self.s)

    def state(self, terms):
        v = sum(amp * (1 + 2*self.var / width**2)**-1.5 for amp, width in terms)
        vals, vecs = np.linalg.eigh(self.w.T @ (self.t + self.s * v) @ self.w)
        c = self.w @ vecs[:, 0]
        mean = c @ (self.s * np.sqrt(8 / np.pi * self.var)) @ c
        return float(vals[0]), float(mean)


def core_terms(scale, lam):
    r0 = CAL['well_minimum_bohr'] * CONST['bohr_A']
    depth = CAL['well_depth_meV'] * CONST['eV_over_kB_K'] / 1000
    return [(depth / (lam**2-1) * math.exp((r0 / scale)**2), scale),
            (-depth * lam**2 / (lam**2-1) * math.exp((r0/(lam*scale))**2), lam*scale)]


def calibrate(pair, binding_neV, lam=1.5):
    target = binding_neV * CONST['eV_over_kB_K'] * 1e-9
    width = CAL['soft_range_bohr'] * CONST['bohr_A']
    amplitude = root(lambda v: pair.state([(-v,width)])[0] + target, 0.9, 1.6)
    scale = root(lambda r: pair.state(core_terms(r,lam))[0] + target, 1.0, 2.6)
    return {'soft': [(-amplitude,width)], 'core': core_terms(scale,lam)}


def zero_scattering(terms, kinetic, step=0.002):
    # Numerov at zero energy, regular s wave. Beyond 36 A all model tails vanish.
    r = np.arange(round(36 / step) + 1)*step
    v = sum(amp * np.exp(-(r/width)**2) for amp,width in terms) / kinetic
    z = v * (step**2 / 12)
    u = np.empty_like(r)
    u[:2] = [0., step]
    for i in range(1, len(u)-1):
        u[i+1] = (2*(1+5*z[i])*u[i] - (1-z[i-1])*u[i-1]) / (1-z[i+1])
    deriv = (u[-1]-u[-5])/(4*step)
    scatter_length = r[-1] - u[-1]/deriv
    nodes = np.sum(u[2:]*u[1:-1] < 0) + int(scatter_length > r[-1])
    return {'scattering_length_A': float(scatter_length), 'zero_energy_nodes': int(nodes)}


def correlation(r,terms,kinetic):
    # Smoothly heal a regular zero-energy radial solution before its distant node.
    step=.002
    grid=np.arange(0.,20.01,step)
    pot=sum(a*np.exp(-(grid/w)**2) for a,w in terms)/kinetic
    z=step**2*pot/12
    u=np.empty_like(grid); u[:2]=[0,step]
    for j in range(1,len(grid)-1):
        u[j+1]=(2*(1+5*z[j])*u[j]-(1-z[j-1])*u[j-1])/(1-z[j+1])
    f=np.empty_like(grid); f[0]=1; f[1:]=u[1:]/grid[1:]; f/=f.max()
    h=18*np.tanh(r/18)
    return (np.interp(h,grid,f),np.interp(h,grid,np.gradient(f,step))*(1-(h/18)**2))


def radial_bound(terms):
    # Independent regular s-wave outward integration, matched to the decaying outer exponential.
    step=.006
    r=np.arange(0.,30.01,step)
    pot=sum(a*np.exp(-(r/w)**2) for a,w in terms)
    def mismatch(binding):
        z=step**2*(pot+binding)/(12*KIN)
        previous,current=0.,step
        for i in range(1,len(r)-1):
            before=previous
            previous,current=current,(2*(1+5*z[i])*current-(1-z[i-1])*previous)/(1-z[i+1])
        deriv=(3*current-4*previous+before)/(2*step)
        return deriv+np.sqrt(binding/KIN)*current
    return 1000*root(mismatch,.0001,.005)


def mesh(count):
    x,w=np.polynomial.legendre.leggauss(count)
    x=(x+1)/2; w=w/2
    # Positive perimetric coordinates. Nodes go to infinity at the upper integration endpoint.
    scale=5.
    w=w*scale/(1-x)**2; x=scale*x/(1-x)
    a,b,c=np.meshgrid(x,x,x,indexing='ij'); wa,wb,wc=np.meshgrid(w,w,w,indexing='ij')
    r=np.stack([(a+b).ravel(),(a+c).ravel(),(b+c).ravel()])
    weight=(wa*wb*wc).ravel()*np.prod(r,axis=0)
    return r,weight


class Three:
    def __init__(self,spec,mixed,scales=(3.5,9.,24.,72.)):
        self.scales=scales
        self.count=spec
        self.mixed=mixed

    def state(self,terms,compute_width):
        r,w=mesh(self.count)
        strengths=[KIN]+[KIN*((1+MASS_RATIO)/2 if self.mixed else 1)]*2
        hs,ds=zip(*(correlation(rr,terms,k) for rr,k in zip(r,strengths)))
        prefactor=np.prod(hs,axis=0)
        loggrad=np.array(ds)/np.array(hs)
        shapes=[]; slopes=[]
        scales=self.scales
        # Pair-specific exponentials on a common Jastrow factor. Include all permutations allowed by isotope.
        for a in scales:
            for b in scales:
                channels = [(0,1,2)] if a==b else ([(0,1,2),(1,0,2),(2,0,1)] if not self.mixed else [(0,1,2)])
                patterns=[channels]
                if self.mixed and a!=b: patterns.append([(1,0,2),(2,0,1)])
                for group in patterns:
                    g=np.zeros_like(w); grad=np.zeros_like(r)
                    for axis,_,_ in group:
                        rates=np.full(3,1/b);rates[axis]=1/a
                        term=np.exp(-np.einsum('i,ip->p',rates,r))
                        g+=term;grad-=rates[:,None]*term
                    shapes.append(prefactor*g)
                    slopes.append(prefactor*(grad+g*loggrad))
        psi=np.array(shapes).T
        grad=np.array(slopes).transpose(1,2,0)
        jac=np.sqrt(w)
        phi=jac[:,None]*psi
        m=phi.T @ phi
        unit=m.diagonal()**-.5
        morph=unit[:,None]*whitener(m*unit[:,None]*unit)
        pot=sum(amp*np.sum(np.exp(-(r/width)**2),axis=0) for amp,width in terms)
        h=phi.T @ (pot[:,None]*phi)
        for i,(a,b,c) in enumerate([(0,1,2),(0,2,1),(1,2,0)]):
            mass=(MASS_RATIO if self.mixed and i==2 else 1)*KIN/2
            cosine=(r[a]**2+r[b]**2-r[c]**2)/(2*r[a]*r[b])
            ga=jac[:,None]*grad[a]; gb=jac[:,None]*grad[b]
            cross=ga.T @ (cosine[:,None]*gb)
            h+=mass*(ga.T @ ga + gb.T @ gb + cross+cross.T)
        e,v=np.linalg.eigh(morph.T @ h @ morph)
        coeff=morph @ v[:,0]
        prob=(phi @ coeff)**2
        out={'energy_mK':1000*float(e[0]),'r12_44_A':float(prob @ r[0]),'r13_A':float(prob @ r[1])}
        if compute_width:
            # Fix a=r12, x in (0,a), y=a-x, z in (0,infinity). Independent conditional quadrature.
            x,wx=np.polynomial.legendre.leggauss(self.count); x=(x+1)/2; wx=wx/2
            z=5*x/(1-x); wz=5*wx/(1-x)**2
            def density(a):
                xg,zg=np.meshgrid(x*a,z,indexing='ij'); wg=np.outer(wx*a,wz)
                rr=np.array([np.full_like(xg,a),xg+zg,a-xg+zg])
                corr=np.prod([correlation_eval(rr[k]) for k in range(3)],axis=0)
                point=np.zeros_like(xg); idx=0
                for s1 in scales:
                    for s2 in scales:
                        # Evaluate uncombined exponent directly to avoid 0*infinity.
                        axes=[0] if s1==s2 else [0,1,2]
                        for ax in axes:
                            point+=coeff[idx]*np.exp(-rr[ax]/s1-(rr[(ax+1)%3]+rr[(ax+2)%3])/s2)
                        idx+=1
                return np.sum(wg*np.prod(rr,axis=0)*(corr*point)**2)
            # Pre-tabulation is shared by every fixed-r integral (sufficient for the healed function).
            rg=np.linspace(0.,200.,40001); fg=correlation(rg,terms,KIN)[0]
            def correlation_eval(x): return np.interp(x,rg,fg)
            lo,hi=1.,15.
            for _ in range(32):
                u,v=lo+(hi-lo)/3,hi-(hi-lo)/3
                if density(u)<density(v): lo=u
                else: hi=v
            peak=(lo+hi)/2; half=density(peak)/2
            out['radial_peak_A']=float(peak)
            out['radial_FWHM_A']=[root(lambda x:density(x)-half,.01,peak),root(lambda x:density(x)-half,peak,40.)]
        return out


def calculate():
    pair = Pair()
    nominal = CAL['dimer_binding_neV']
    fits = calibrate(pair, nominal)
    report = {'two_body': {}, 'trimer_convergence': [], 'input_binding_scan': []}
    for name,terms in fits.items():
        energy,mean = pair.state(terms)
        report['two_body'][name] = {'terms_amplitude_K_width_A': terms, 'bound_mK': -1000*energy,
            'mean_A':mean, 'independent_shooting_B2_mK':radial_bound(terms), 'mixed_pair':zero_scattering(terms,KIN*(1+MASS_RATIO)/2)}
    for spec in NUM['trimer_packing']:
        row = {'nodes_per_axis':spec}
        for tag,mixed in [('444',False),('443',True)]:
            obj = Three(spec,mixed)
            for name,terms in fits.items():
                row[name+'_'+tag] = obj.state(terms,not mixed and spec==NUM['trimer_packing'][-1])
            if spec==NUM['trimer_packing'][1]:
                for sign in [-1,1]:
                    en = nominal + sign*CAL['dimer_binding_uncertainty_neV']
                    for name,terms in calibrate(pair,en).items():
                        report['input_binding_scan'].append({'binding_neV':en,'type':tag,'model':name,**obj.state(terms,False)})
        report['trimer_convergence'].append(row)
    large = NUM['trimer_packing'][-1]
    report['ritz_basis_check'] = {}
    report['matched_two_body_shapes'] = []
    for tag,mixed in [('444',False),('443',True)]:
        expanded=Three(large,mixed,(3.5,6.,9.,15.,24.,72.))
        for name,terms in fits.items():
            report['ritz_basis_check'][name+'_'+tag]=expanded.state(terms,not mixed)
        for lam in [1.25,2.0]:
            terms=calibrate(pair,nominal,lam)['core']
            report['matched_two_body_shapes'].append({'width_ratio':lam,'species':tag,
                **expanded.state(terms,False)})
    ref = report['ritz_basis_check']
    held=DATA['held_out']
    report['cross_checks']={}
    for name in fits:
        homo=ref[name+'_444']; mixed=ref[name+'_443']; fwhm=homo['radial_FWHM_A']
        report['cross_checks'][name]={
            'mixed_to_homo_pair_length_ratio': mixed['r13_A']/homo['r12_44_A'],
            'B3_mixed_above_dimer_mK':-mixed['energy_mK']-report['two_body'][name]['independent_shooting_B2_mK'],
            'FWHM_model_minus_reported_A': [float(x-y) for x,y in zip(fwhm,held['homotrimer_reported_FWHM_endpoints_A'])]}
        assert ref[name+'_443']['energy_mK'] < -report['two_body'][name]['bound_mK']
        assert report['two_body'][name]['mixed_pair']['zero_energy_nodes'] == 0
        assert 6 < ref[name+'_444']['r12_44_A'] < 15
    return report


def compare(x,y):
    if isinstance(x, dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,(tuple,list)):
        assert len(x)==len(y)
        for i,j in zip(x,y): compare(i,j)
    elif isinstance(x,(int,float)):
        assert math.isclose(x,y,rel_tol=2e-6,abs_tol=3e-6),(x,y)
    else:
        assert x==y


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    results=calculate()
    dest=HERE/'results.json'
    if args.check:
        compare(results,json.loads(dest.read_text(encoding='utf-8-sig')))
        print('3569 helium clusters OK')
    else:
        dest.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
