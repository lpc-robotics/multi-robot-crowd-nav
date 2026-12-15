"""Two-second fixed-mode forecasts from an observed prefix, with velocity diffusion."""
import numpy as np
from ..model import SharedParameters, interaction_fields

DT = .1
STEPS = 20
MEMBERS = 64
SHARED = SharedParameters()
PUBLIC = ('P','R','yaw','body')
SLOPE = (np.arange(6)-2.5)/1.75


def direction(theta):
    return np.stack([np.cos(theta),np.sin(theta)], axis=-1)


def arc(position, theta, speed, omega, seconds):
    half = .5*omega*seconds
    return position + (speed*seconds*np.sinc(half/np.pi))[...,None]*direction(theta+half)


def visible(p,body,r,fov):
    delta=r-p[...,None,:]
    angle=np.arctan2(delta[...,1],delta[...,0])-body[...,None]
    angle=np.abs(np.degrees(np.arctan2(np.sin(angle),np.cos(angle))))
    return (np.linalg.norm(delta,axis=-1)<fov[0]) & ((angle<fov[1]/2) | (fov[1]>=360))


def prefix(data, t):
    return {k:data[k][:t+1] for k in PUBLIC}


def origin(obs, fov, person=0):
    p=obs['P']; n=len(p)
    if n<9:
        raise ValueError('0.8 seconds of observed pedestrian history required')
    speeds=np.einsum('t,tjd->jd',SLOPE,p[-6:])
    reference=SLOPE @ p[-9:-3,person]
    v=speeds[person]
    old=reference
    cross=old[0]*v[1]-old[1]*v[0]
    turn=float(np.arctan2(cross,old @ v)/.3) if min(np.linalg.norm(old),np.linalg.norm(v))>=.1 else 0.
    span=min(n, int(np.ceil(fov[3]/DT))+3)
    r=obs['R'][-span:]; yaw=obs['yaw'][-span:]
    seen=visible(p[-span:,person],obs['body'][-span:,person],r,fov)
    pos=np.full(r.shape[1:],np.nan);theta=np.full(r.shape[1],np.nan)
    speed=np.zeros_like(theta);omega=np.zeros_like(theta)
    for j in range(len(theta)):
        available=np.flatnonzero(seen[:,j])
        if not len(available):
            continue
        k=available[-1];age=(len(r)-1-k)*DT
        if age>fov[3]:
            continue
        th=yaw[k,j]
        if k and seen[k-1,j]:
            delta=th-yaw[k-1,j]
            omega[j]=np.arctan2(np.sin(delta),np.cos(delta))/DT
            speed[j]=np.linalg.norm(r[k,j]-r[k-1,j])/DT
        pos[j]=arc(r[k,j],th,speed[j],omega[j],age)
        theta[j]=th+omega[j]*age
    return dict(p=p[-1,person],v=v,u0=reference,r=pos,theta=theta,speed=speed,omega=omega,
                other=np.delete(p[-1],person,axis=0),other_v=np.delete(speeds,person,axis=0),
                ct=turn,seen=seen[-1].copy(),n=p.shape[1])


def stack(states):
    return {k:np.stack([s[k] for s in states]) for k in states[0]}


def fields(state, position, time, lookahead, use_turn):
    w=state['omega'] if use_turn else np.zeros_like(state['omega'])
    theta=state['theta']; speed=state['speed']
    if use_turn:
        robot=arc(state['r'],theta,speed,w,time)
    else:
        robot=state['r']+(speed*time)[...,None]*direction(theta)
    heading=theta+w*time
    point=arc(robot,heading,speed,w,lookahead)+SHARED.front_offset*direction(heading+w*lookahead)
    neighbors=state['other']+state['other_v']*time
    return interaction_fields(dict(position=position,robots=robot,robot_directions=direction(heading),
        front_points=point,neighbors=neighbors,normalization=state['n'],bounds=[0,30,0,23]),SHARED)


def design_columns(state, velocity, variant, lookahead):
    f=fields(state,state['p'],0.,lookahead if variant=='preview' else 0.,variant=='preview')
    env=f['wall']+f['human']
    radial,front=f['radial'],f['front']
    if variant=='without_robot':
        radial,front=np.zeros_like(radial),np.zeros_like(front)
    else:
        env=env+f['body']
    return np.stack([state['u0']-velocity,radial,front],axis=-1),env


def forecast(states, model, noise):
    """All states come from origin(prefix). noise is [step, origin, path, 2, 2]."""
    b=stack(states)
    count=len(states); members=noise.shape[2]
    if noise.shape!=(STEPS,count,members,2,2):
        raise ValueError('unexpected integration noise shape')
    s={k:np.repeat(v,members,axis=0) for k,v in b.items()}
    pos=s['p'].copy();vel=s['v'].copy()
    paths=[]; velocities=[]
    name=model['kind']
    for i in range(STEPS):
        z=noise[i].reshape(-1,2,2)
        if name in ('CV','CT'):
            w=s['ct'] if name=='CT' else np.zeros(len(pos))
            theta=np.arctan2(s['v'][:,1],s['v'][:,0])
            pos=arc(s['p'],theta,np.linalg.norm(s['v'],axis=1),w,(i+1)*DT)
            vel=np.linalg.norm(s['v'],axis=1)[:,None]*direction(theta+w*(i+1)*DT)
        elif name=='first':
            f=fields(s,pos,i*DT,0.,False)
            beta,gr,gf=model['coef']
            drift=beta*s['v']+gr*f['radial']+gf*f['front']+f['human']+f['wall']+f['body']
            vel=drift*np.minimum(1.,3./np.maximum(np.linalg.norm(drift,axis=-1),1e-12))[:,None]
            pos=pos+vel*DT+np.sqrt(2*model['D']*DT)*z[:,0]
        else:
            variant=model['variant']
            f=fields(s,pos,i*DT,model['T'],variant=='preview')
            restore,gr,gf=model['coef']
            a=restore*(s['u0']-vel)+f['human']+f['wall']
            if variant!='without_robot':
                a+=gr*f['radial']+gf*f['front']+f['body']
            dv=np.sqrt(model['Q']*DT)*z[:,0]
            pos=pos+vel*DT+.5*a*DT**2+.5*DT*dv+np.sqrt(model['Q']*DT**3/12)*z[:,1]
            vel=vel+a*DT+dv
        paths.append(pos.reshape(count,members,2).copy())
        velocities.append(vel.reshape(count,members,2).copy())
    return np.stack(paths,axis=2),np.stack(velocities,axis=2)
