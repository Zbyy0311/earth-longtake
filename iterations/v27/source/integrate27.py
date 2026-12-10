import bpy,string,sys,json,os,hashlib
from pathlib import Path
T=Path(os.environ['TEMP'])/'MM_V27'
scene=bpy.data.scenes['V27 film solve | physical reference rebuild']
if bpy.context.window:bpy.context.window.scene=scene
mode=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'dry-run'
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
f=Path(args[1]).resolve() if len(args)>1 else T/'V27_integrate_manifest.json'
assert f.parent == T.resolve(), f
cfg=json.loads(f.read_text(encoding='utf-8-sig')) if f.exists() else {'packages':[]}
modeset=set()
def recursion(collection):
 yield collection
 for child in collection.children:
  yield from recursion(child)
def remove_root_prefix(prefixes):
 deleted=[]
 for co in list(recursion(scene.collection)):
  if co==scene.collection or not co.name.startswith(tuple(prefixes)):continue
  for parent in list(recursion(scene.collection)):
   if co.name in parent.children: parent.children.unlink(co)
  deleted.append(co.name)
 return deleted
audit={'imported':[],'camera':scene.camera.name,'fps':scene.render.fps,'range':[scene.frame_start,scene.frame_end],'mode':mode}
for package in cfg['packages']:
 key=package['id'];path=Path(package['blend']).resolve();wanted=package['collections']
 assert key and key not in modeset and path.is_file() and wanted
 modeset.add(key)
 drops=remove_root_prefix(package.get('drop_collection_prefixes',[])) if package.get('drop_collection_prefixes') else []
 for n in package.get('hide_objects_exact',[]):
  obj=scene.objects.get(n)
  assert obj is not None,(key,'old object absent',n)
  obj.hide_render=True
  obj.hide_viewport=True
  drops.append(n)
 with bpy.data.libraries.load(str(path),link=False) as (db0,db1):
  for n in wanted:assert n in db0.collections,(path,n,db0.collections)
  db1.collections=list(wanted)
 pack=bpy.data.collections.new('V27 | Approved package '+key);scene.collection.children.link(pack)
 imported=[]
 for co in db1.collections:
  assert co is not None
  if co.name not in pack.children:pack.children.link(co)
  ob=[a.name for a in co.all_objects if a.type=='CAMERA']
  assert not ob,(key,'package must NOT include duplicated cameras',ob)
  imported.append((co.name,len(co.all_objects)))
 audit['imported'].append({'key':key,'collections':imported,'dropped':drops,'source_hash':hashlib.sha256(path.read_bytes()).hexdigest()})
# Evidentiary points and stage tests live separately from final geometry and are never rendered.
for co in recursion(scene.collection):
 if co.name.startswith('V27 survey overlays'):
  co.hide_render=True;co.hide_viewport=True
scene.frame_set(1)
assert scene.render.fps==60
assert scene.camera.name.startswith('V27 gravity')
assert mode=='dry-run' or mode.startswith('qa-') or len(cfg['packages'])>=4
(T/f'V27_merge_audit_{mode}.json').write_text(json.dumps(audit,indent=2))
if mode!='dry-run':
 assert mode.startswith('qa-') or len(cfg['packages'])>=4,'Incomplete scene. Do not export as final.'
 bpy.context.preferences.filepaths.save_version=0
 bpy.ops.wm.save_as_mainfile(filepath=str(T/f'MM_pre_engine_V27_integrated_{mode}.blend'))
print('packages',audit['imported'])

