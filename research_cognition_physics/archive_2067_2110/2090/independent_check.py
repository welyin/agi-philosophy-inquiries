"""Label exchange through the closed channels of two separated material stops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
WEIGHTS = np.array([2/3,1/3])
GAP = 2.5


def green(x, distance):
    if np.all((x > 0) & (x < 4)):
        k = np.arccos(1-x/2)
        return -1j*np.exp(1j*distance*k)/np.sqrt(x*(4-x))
    assert np.all((x < 0) | (x > 4))
    h = np.sign(x-2)/np.sqrt(x*(x-4))
    q = -np.sign(x-2)*np.exp(-np.arccosh(abs(2-x)/2))
    return h*q**distance


def amplitudes(energy, distance):
    x = np.atleast_1d(energy)
    pg,pe = WEIGHTS
    b = np.zeros((len(x),2,2),complex)
    b[:,0,0] = 1+pg*green(x+GAP,0)+pe*green(x,0)
    b[:,1,1] = 1+pe*green(x-GAP,0)+pg*green(x,0)
    b[:,0,1] = b[:,1,0] = np.sqrt(pg*pe)*green(x,distance)
    c = np.zeros_like(b)
    c[:,0,0] = pg*green(x+GAP,distance)
    c[:,1,1] = pe*green(x-GAP,distance)
    plus,minus = np.linalg.inv(b+c),np.linalg.inv(b-c)
    same,cross = (plus+minus)/2,(plus-minus)/2
    phase = np.exp(1j*distance*np.arccos(1-x/2))
    v = np.sqrt(x*(4-x))
    # Within a group the first slot has weight pe and the second pg.
    factors = [np.column_stack((np.sqrt(pe)*np.ones(len(x)),np.sqrt(pg)*phase)),
               np.column_stack((np.sqrt(pe)*phase,np.sqrt(pg)*np.ones(len(x))))]
    outputs = []
    for reflect in (True,False):
        a = np.zeros_like(b)
        for j in range(2):
            bra = factors[j] if reflect else factors[j].conj()
            for i in range(2):
                block = same if i==j else cross
                a[:,j,i] = 1j/v*np.einsum('ni,nij,nj->n',bra,block,factors[i])
                if not reflect and j==i:
                    a[:,j,i] += 1
        outputs.append(a)
    r,t = outputs
    test = r.conj().swapaxes(1,2)@r+t.conj().swapaxes(1,2)@t
    np.testing.assert_allclose(test,np.broadcast_to(np.eye(2),test.shape),atol=2e-14,rtol=0)
    return outputs


def bare_contact(x, d):
    # Independent contact equation on both actual sites with all four internal words.
    u = np.sqrt(WEIGHTS)
    p = np.outer(u,u)
    pot = np.zeros((8,8))
    pot[:4,:4] = -np.kron(p,np.eye(2))
    pot[4:,4:] = -np.kron(np.eye(2),p)
    kinetic = x+GAP-GAP*np.array([0,1,1,2])
    onsite = np.diag([green(z,0) for z in kinetic])
    offsite = np.diag([green(z,d) for z in kinetic])
    propagator = np.block([[onsite,offsite],[offsite,onsite]])
    wavenumber = np.arccos(1-x/2)
    phase = np.exp(1j*wavenumber*d)
    incoming = np.vstack((np.eye(4)[:,[2,1]],phase*np.eye(4)[:,[2,1]]))
    source = pot@np.linalg.solve(np.eye(8)-propagator@pot,incoming)
    low,high = source[[2,1]],source[[6,5]]
    v = np.sqrt(x*(4-x))
    return [-1j/v*(low+phase*high),np.eye(2)-1j/v*(low+phase.conjugate()*high)]


def budget(d):
    pg,pe = WEIGHTS
    near = .46
    vmax,vmin = 2.,np.sqrt(4-.04**2)
    h = 1/np.sqrt(near*(4+near))
    hprime = (2+near+0.08)*h**3
    decay = np.exp(-np.arccosh(1+near/2))
    small = pg*h*decay**d
    base = 1-pe*h-np.sqrt(pg*pe)/vmin
    inv = 1/(base-small)
    assert base>small
    cross = small*inv**2
    bound = min(1.,2*(cross/vmin)**2)
    vp = .04/vmin
    prime = (pg*hprime+pg*vp/vmin**2 +
             np.sqrt(pg*pe)*(d+vp)/vmin**2 + pg*decay**d*(hprime+d*h*h))
    amp_prime = vp*inv/vmin**2+(2*d*inv/vmin+inv**2*prime)/vmin
    return bound,amp_prime,decay


def run():
    cfg = json.loads((HERE.parent/'2089'/'inputs.json').read_bytes())
    pair = json.loads((HERE/'inputs.json').read_bytes())
    assert pair['sites'][1]-pair['sites'][0] == 2
    np.testing.assert_allclose([pair['hop'],pair['g'],pair['gap'],pair['ground_weight']],
                               [1,1,GAP,WEIGHTS[0]])
    assert (cfg['hopping'],cfg['attraction'],cfg['stop_gap']) == (1,1,GAP)
    np.testing.assert_allclose(cfg['read_band'],[1.96,2.04])
    for d in (1,2,3,8):
        for x in (1.96,2.,2.04):
            for a,b in zip(amplitudes(x,d),bare_contact(x,d)):
                np.testing.assert_allclose(a[0],b,rtol=0,atol=2e-14)
    n=65536
    edge = np.linspace(-1.,1.,n+1)
    x = 2+.04*(edge[:-1]+edge[1:])/2
    weights = np.diff((edge+np.sin(np.pi*edge)/np.pi)/2)
    summaries=[]
    for d in (2,3):
        r,t = amplitudes(x,d)
        p = abs(r[:,1,0])**2+abs(t[:,1,0])**2
        limit,slope,decay = budget(d)
        assert max(p)<limit
        center = bare_contact(2.,d)
        ch = sum(np.einsum('n,nai,nbj->abij',weights,a,a.conj(),optimize=True) for a in (r,t))
        sch = ch.reshape(4,4)
        initial = np.diag([1.,0.]).ravel()
        pop = ch[[0,1],[0,1],:,:][:,[0,1],[0,1]].real
        pq = sum(np.abs(a[1,0])**2 for a in center)
        rows=[]
        for m in (1,2,10,79,158):
            raw = (np.linalg.matrix_power(sch,m)@initial).reshape(2,2)
            monitored = np.linalg.matrix_power(pop,m)@np.array([1.,0.])
            one_error = np.sqrt(8)*slope*.04/n
            np.testing.assert_allclose(raw.trace(),1.,atol=2e-12)
            rows.append(dict(packets=m,unmonitored_final_01=raw[1,1].real,
                             monitored_final_01=monitored[1],
                             monitored_ever_changed=1-pop[0,0]**m,
                             integration_probability_error_upper=m*one_error+1e-10))
        one = .04/n*2*np.sqrt(2)*slope + 1e-10
        summaries.append(dict(distance=d,center_exchange_reflected=abs(center[0][1,0])**2,
                              center_exchange_transmitted=abs(center[1][1,0])**2,
                              center_total=pq,band_uniform_exchange_interval=[min(p)-one,max(p)+one],
                              tracked=rows))
    bounds = []
    for d in (2,3,6,10,12,16):
        limit,_,decay = budget(d)
        bounds.append(dict(distance=d,uniform_one_exchange_upper=limit,
                           upper_after_158_coherent=min(1.,158**2*limit),
                           upper_ever_changed_with_158_checks=1-(1-limit)**158))
    def tidy(x):
        if isinstance(x,dict):
            return {k:tidy(v) for k,v in x.items()}
        if isinstance(x,list):
            return list(map(tidy,x))
        if isinstance(x,int):
            return x
        return float(f'{x:.10g}')
    return tidy(dict(registered_spectrum=summaries,all_distances_decay_base_upper=decay,spacing_bound=bounds))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    path=HERE/'independent_results.json'
    data=(json.dumps(run(),indent=2)+'\n').encode()
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit('registered separated-stop calculation differs')
    else:
        path.write_bytes(data)
    print('2090 virtual exchange',hashlib.sha256(data).hexdigest()[:12])
