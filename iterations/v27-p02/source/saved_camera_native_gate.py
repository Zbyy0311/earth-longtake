"""Read-only Blender camera regression gate. blender -b FILE --python this.py -- OUT.json"""
import bpy,sys,json,math,statistics
from pathlib import Path
sc=bpy.context.scene
assert sc.name.startswith('V27 film solve'), sc.name
rows=[]
def shortest(q,r):
    q=tuple(map(float,q));r=tuple(map(float,r))
    qn=math.hypot(*q);rn=math.hypot(*r)
    q=tuple(x/qn for x in q);r=tuple(x/rn for x in r)
    chord=min(math.hypot(*(a-b for a,b in zip(q,r))),math.hypot(*(a+b for a,b in zip(q,r))))
    return math.degrees(4*math.asin(min(1.,chord/2)))
def delta(a,b):
    return {
      'distance':(b[0]-a[0]).length,
      'rotation_deg':shortest(a[1],b[1]),
      'focal':b[2]-a[2], 'shift': [b[3][k]-a[3][k] for k in range(2)],
      'camera_changed':a[4]!=b[4],
      'projection_changed':a[5]!=b[5],
      'sensor_changed':a[6]!=b[6],
    }
prev=None
for f in range(806,1118):
    sc.frame_set(f)
    graph=bpy.context.evaluated_depsgraph_get()
    camera=sc.camera
    if not camera:raise RuntimeError('No active camera at '+str(f))
    ev=camera.evaluated_get(graph)
    data=ev.data; loc=ev.matrix_world.translation.copy(); q=ev.matrix_world.to_quaternion().normalized()
    val=(loc,q,data.lens,(data.shift_x,data.shift_y),camera.name_full,data.type,(data.sensor_fit,data.sensor_width,data.sensor_height))
    entry=dict(frame=f,time_sec=(f-1)*sc.render.fps_base/sc.render.fps,camera=val[4],location=list(loc),quaternion=list(q),lens=val[2],shift=val[3],type=val[5],sensor=val[6])
    if prev is not None:entry['incoming']=delta(prev,val)
    prev=val
    rows.append(entry)
for i,e in enumerate(rows[1:],1):
    w=[u['incoming'] for u in rows[max(1,i-6):min(len(rows),i+7)] if u is not e]
    d=e['incoming']
    d['step_vs_neighbor_median']=d['distance']/max(1e-5,statistics.median(u['distance'] for u in w))
    d['rotation_vs_neighbor_median']=d['rotation_deg']/max(1e-4,statistics.median(u['rotation_deg'] for u in w))
    d['flag']=d['camera_changed'] or d['projection_changed'] or d['sensor_changed'] or abs(d['focal'])>.02 or max(map(abs,d['shift']))>1e-5 or (d['rotation_deg']>.5 and d['rotation_vs_neighbor_median']>3) or (d['distance']>.02 and d['step_vs_neighbor_median']>3)
out=dict(scene=sc.name,fps=sc.render.fps,fps_base=sc.render.fps_base,markers=[{'frame':m.frame,'camera':m.camera.name_full} for m in sc.timeline_markers if m.camera],frames=rows)
out['flagged_f']= [e['frame'] for e in rows[1:] if e['incoming']['flag']]
Path(sys.argv[sys.argv.index('--')+1]).write_text(json.dumps(out,indent=1))
for e in rows[1:]:
    if e['frame'] in (840,841,842,1080,1081,1096,1097) or e['incoming']['flag']:
        print(e['frame'],e['time_sec'],e['incoming'],flush=True)


