"""Two-Hz public-state-only view. The corridor decision stays in the observer log."""
import argparse
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from arena_module2_validation.field import COST, SIGMA
from .downstream_viz import Viz
from .foxglove_viz_node import _make_marker

QUERY = np.stack(np.meshgrid(np.arange(.5, 6.51, .25), np.arange(-1.75, 1.76, .25)), axis=-1).reshape(-1, 2)


class EncounterViz(Viz):
    def show(self, robot, msg):
        state = json.loads(msg.data)
        t = state['stamp_s']
        if 0 <= t-self.sent.get(robot, -1.) < .49: return
        self.sent[robot] = t
        guard = state['review']
        self.corridor_pubs[robot].publish(String(data=json.dumps(dict(stamp_s=t, **guard), allow_nan=False)))
        origin, yaw = np.asarray(state['odom'][:2]), state['odom'][2]
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        markers = []

        def point(u, v, z):
            x, y = origin + rot@[u, v]
            return Point(x=float(x), y=float(y), z=float(z))

        def marker(name, idx, kind, color, alpha):
            m = _make_marker(name, idx, kind, t, color, alpha)
            m.lifetime.nanosec = 750000000
            markers.append(m)
            return m

        if guard['status'] == 'observed':
            pos = np.array([p['forecast_xy'][-1] for p in state['tracks']])
            q = np.array([p['probs'] for p in state['tracks']])
            delta = QUERY[:, None] - (pos-origin)@rot
            mass = np.exp(-.5*(delta**2).sum(-1)/SIGMA**2)/(2*np.pi*SIGMA**2)
            for name, field, color, z in [('density', mass.sum(1), (.24, .65, 1.), .035),
                                            ('risk', mass@(q@COST), (1., .23, .10), .065)]:
                for level, (lo, hi) in enumerate([(.04, .20), (.20, .50), (.50, np.inf)]):
                    pts = QUERY[(lo<=field) & (field<hi)]
                    if not len(pts): continue
                    m = marker(name, level, Marker.CUBE_LIST, color, .2+.21*level)
                    m.scale.x = m.scale.y = .23
                    m.scale.z = .015
                    m.points = [point(x, y, z) for x, y in pts]
            width, centre = guard['gap_m'], guard['center_m']
            lane = marker('lane', 0, Marker.LINE_STRIP, (.18, .84, .92), .8)
            lane.scale.x = .05
            lane.points = [point(u, centre+a*width/2, .08) for u, a in
                           ((.5, 1), (6.5, 1), (6.5, -1), (.5, -1), (.5, 1))]
            tag = marker('summary', 0, Marker.TEXT_VIEW_FACING, (.35, 1., .9), 1.)
            tag.pose.position = point(3.5, centre, 1.2)
            tag.scale.z = .22
            tag.text = f"+2s | N={guard['count']:.2f} | gap={width:.2f}m | mean risk={guard['burden']:.2f}"
            problem = [k for k in ('entry', 'blocked') if guard[k+'_review']]
        else:
            problem = ['unavailable']
        if problem:
            warning = marker('watch_2s', 0, Marker.TEXT_VIEW_FACING, (1., .68, .22), 1.)
            warning.pose.position = point(3.5, 0., 1.56)
            warning.scale.z = .24
            warning.text = 'Review | '+' & '.join(problem)
        self.pubs[robot].publish(MarkerArray(markers=markers))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--robots', required=True)
    args, ros = p.parse_known_args()
    rclpy.init(args=ros)
    node = EncounterViz(args.robots.split(','))
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
