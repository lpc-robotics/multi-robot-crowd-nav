"""Independent Gaussian field and uniform-corridor queries, SI units."""
import numpy as np
from scipy.special import ndtr
SIGMA=.45
COST=np.array([0.,.40,.15,1.5,.90])
PASSAGE=np.array([1.,1.45,1.25,1.8,1.75])

def box_mass(x,box,sigma=SIGMA):
    l,h,b,t=box
    return ((ndtr((h-x[...,0])/sigma)-ndtr((l-x[...,0])/sigma))*
            (ndtr((t-x[...,1])/sigma)-ndtr((b-x[...,1])/sigma)))

def occupancy(paths,q,box):
    # K x mode x person x particle x horizon x 2
    return np.einsum('kmnh,nm->khm',box_mass(paths,box).mean(3),q)

def grid(query,p,v,q,sigma=SIGMA):
    # mode x person x particle x 2
    d=(query-p[...,None,:])/sigma
    k=np.exp(-.5*(d*d).sum(-1))/(2*np.pi*sigma**2*p.shape[2])
    rho=np.einsum('mnag,nm->mg',k,q)
    momentum=np.einsum('mnag,nm,mnad->mgd',k,q,v)
    return rho,momentum

def free_gap(x,box):
    """Widest horizontal straight lane, after projecting .75 m inflated person discs onto y."""
    l,h,b,t=box
    dx=np.maximum(0,np.maximum(l-x[:,0],x[:,0]-h))
    y=x[dx<.75,1]; rad=np.sqrt(.75**2-dx[dx<.75]**2)
    intervals=sorted(zip(np.clip(y-rad,b,t),np.clip(y+rad,b,t)))
    best=(0.,(b+t)*.5)
    last=b
    for begin,end in intervals+[(t,t)]:
        if begin-last>best[0]:best=(begin-last,(begin+last)*.5)
        last=max(last,end)
    return np.array(best)

def box_ahead(ego):
    x,y=ego
    return (x+.5,x+6.5,y-1.8,y+1.8)

def frame(x,v,q,box):
    l,h,b,t=box
    query=np.stack(np.meshgrid(np.linspace(l,h,13),np.linspace(b,t,9)),axis=-1).reshape(-1,2)
    rho,j=grid(query,x,v,q)
    mean=np.einsum('mnd,nm->nd',x.mean(2),q)
    mass=np.einsum('mn,nm->m',box_mass(x,box).mean(2),q)
    return dict(rho=rho.sum(0),momentum=j.sum(0),count=mass.sum(),burden=mass@COST,gap=free_gap(mean,box))
