"""Two-Hz display of the +1 s forecast. Only consumes estimated state."""
import argparse,json
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from std_msgs.msg import String
from visualization_msgs.msg import Marker,MarkerArray
import numpy as np
from arena_module2_validation.guard import from_state
from arena_module2_validation.entry_score import scored
from .foxglove_viz_node import _make_marker
from arena_module2_validation.field import box_ahead,box_mass,free_gap,COST,SIGMA

class Viz(Node):
    def __init__(self,names,entry_review=False):
        super().__init__('module2_downstream_viz')
        self.corridor_pubs={n:self.create_publisher(String,f'/{n}/module2/corridor',2) for n in names}
        self.sent={}
        self.entry_review=entry_review
        self.pubs={}
        for n in names:
            self.pubs[n]=self.create_publisher(MarkerArray,f'/{n}/module2/downstream',2)
            self.create_subscription(String,f'/{n}/module2/state',lambda msg,r=n:self.show(r,msg),2)
    def show(self,r,msg):
        s=json.loads(msg.data);t=s['stamp_s']
        if 0<=t-self.sent.get(r,-1)<.49:return
        self.sent[r]=t
        tracks=[z for z in s['tracks'] if z.get('forecast_xy') and z.get('probs')]
        guard=from_state(s) if len(tracks)==len(s['tracks']) else dict(status='unavailable')
        if self.entry_review:guard=scored(s,guard)
        self.corridor_pubs[r].publish(String(data=json.dumps(dict(stamp_s=t,**guard),allow_nan=False)))
        if not tracks or guard['status']=='unavailable':return
        x=np.array([z['forecast_xy'][9] for z in tracks]);q=np.array([z['probs'] for z in tracks])
        ego=np.asarray(s['odom'][:2]);a=s['odom'][2]
        rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        local=(x-ego)@rot
        box=box_ahead([0,0]);count=box_mass(local,box);w,c=free_gap(local,box)
        def pt(u,v,z=.08):
            px,py=ego+rot@[u,v]
            return Point(x=float(px),y=float(py),z=float(z))
        scene=[]
        def add(name,idx,kind,color,alpha):
            m=_make_marker(name,idx,kind,t,color,alpha);m.lifetime.nanosec=750000000
            scene.append(m);return m
        # Approximate display from public mixture means. Do not use it for scoring.
        query=np.stack(np.meshgrid(np.arange(.5,6.51,.25),np.arange(-1.75,1.76,.25)),axis=-1).reshape(-1,2)
        mass=np.exp(-.5*((query[:,None]-local)**2).sum(-1)/SIGMA**2)/(2*np.pi*SIGMA**2)
        for name,field,rgb,z in [('density',mass.sum(1),(.24,.65,1.),.035),
                                 ('risk',mass@(q@COST),(1.,.23,.10),.065)]:
            for level,(lo,hi) in enumerate([(.04,.20),(.20,.50),(.50,np.inf)]):
                coords=query[(lo<=field)&(field<hi)]
                if len(coords):
                    cells=add(name,level,Marker.CUBE_LIST,rgb,.2+.21*level)
                    cells.scale.x=cells.scale.y=.23
                    cells.scale.z=.015
                    cells.points=[pt(u,v,z) for u,v in coords]
        lane=add('lane',0,Marker.LINE_STRIP,(.2,1.,.6),.8);lane.scale.x=.05
        lane.points=[pt(u,c+side*w/2) for u,side in ((.5,1),(6.5,1),(6.5,-1),(.5,-1),(.5,1))]
        tag=add('summary',0,Marker.TEXT_VIEW_FACING,(.35,1.,.9),1.)
        tag.pose.position=pt(3.5,c,1.2);tag.scale.z=.22
        tag.text=f'+1s | N={count.sum():.2f} | risk={count@q@COST:.2f} | gap={w:.2f}m'
        review=guard.get('entry_review',guard['watch'])
        if review or guard['narrow']:
            warning=add('watch_2s',0,Marker.TEXT_VIEW_FACING,(1.,.65,.2),1.)
            warning.pose.position=pt(3.5,c,1.53);warning.scale.z=.24
            warning.text='+2s | '+('entry review ' if review else '')+('gap uncertain' if guard['narrow'] else '')
        self.pubs[r].publish(MarkerArray(markers=scene))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--robots');p.add_argument('--entry-review',action='store_true');args,ros=p.parse_known_args()
    rclpy.init(args=ros);node=Viz(args.robots.split(','),args.entry_review)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.destroy_node();rclpy.try_shutdown()
