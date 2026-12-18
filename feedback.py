"""Compact native observations for Hermes. No construction or placement logic."""
from engine import save,read,exe,sp
import math
def shape_summary(data):
    # Many stock files have thousands of seams. Report axial ranges of cylindrical
    # faces, including at both extremes, without guessing bore vs outer surface.
    edges={}
    for e in data.get('edges',[]):
        for face in e.get('name','').split('|'):
            edges.setdefault(face,[]).extend(e[k] for k in ('start','mid','end') if e.get(k))
    features={}
    for f in data.get('faces',[]):
        c=f.get('cylinder')
        if not c:continue
        axis=c['axis'];i=max(range(3),key=lambda k:abs(axis[k]))
        if abs(axis[i])<.999999:continue
        points=edges.get(f['name'],[])
        if not points:continue
        vals=[p[i] for p in points]
        key=('XYZ'[i],*[round(x,3) for j,x in enumerate(c['origin']) if j!=i],
             round(c['radius']*2,4),round(min(vals),3),round(max(vals),3))
        features.setdefault(key,f['index'])
    if not features:return data
    ordered=[]
    for axis in 'XYZ':
        rows=[r for r in features if r[0]==axis]
        if rows:
            ordered.extend([min(rows,key=lambda r:r[4]),max(rows,key=lambda r:r[5])])
    ordered.extend(sorted(features,key=lambda r:r[4]-r[5]))
    unique=list(dict.fromkeys(ordered))
    return dict(body=data.get('body'),total_faces=len(data['faces']),axis_parallel_groups=len(unique),
        columns='axis, centre on other axes in XYZ order, diameter, axial min, max, example face index. Edge samples in mm. Both internal and external surfaces included. Inspect before choosing a mating face.',
        cylinders=[[*row,features[row]] for row in unique[:28]])
def assess(poses):
    from motion_bodies import movement
    checks=[]
    common=None
    if not poses or len(poses)%2!=1:
        return dict(poses=[],drive_observed=False,moving_bodies=[],scope='Incomplete motion sequence')
    for i in range(1,len(poses),2):
        drive=poses[i]
        value=(drive.get('values') or [{}])[0].get('value')
        target=(drive.get('requested') or [{}])[0].get('value')
        paths=movement(poses[i-1],poses[i+1])
        common=paths if common is None else common.intersection(paths)
        ok=bool(drive.get('moved') and paths and value is not None and target is not None and math.isclose(value,target,abs_tol=1e-5)
                and not drive.get('errors') and not drive.get('conflicts') and not drive.get('stopped_by_contact') and not drive.get('stopped_by_loop'))
        checks.append(dict(target=target,actual=value,transforms_changed=bool(paths),confirmed=ok,reason=drive.get('reason') if paths else 'No solid changed world placement'))
    return dict(poses=checks,drive_observed=bool(common) and all(q['confirmed'] for q in checks),moving_bodies=sorted(name for _,name in (common or set())),
                scope='Body motion only. Verify the intended body, axis, clearance and attachment separately.')
def probe(folder,src,sweep,tag,*,return_trip=False):
    """Drive a temporary in-memory copy. Never write to the source design."""
    if not src.is_file():return {'error':'No saved design to check.'}
    a,b=sweep['from'],sweep['to']
    if a==b or sweep.get('index',0)!=0:return {'error':'Need a nonzero range on the first degree of freedom.'}
    pose=dict(command='component.list',params=dict(compact=True,bodies=True))
    cmds=[pose]
    for i in ([1,2,3,4,3,2,1,0] if return_trip else range(1,5)):
        cmds.extend([dict(command='joint.drive',params=dict(joint=sweep['joint'],value=a+(b-a)*i/4)),pose])
    script=folder/(tag+'.commands.json')
    report=folder/(tag+'.json')
    save(script,dict(commands=cmds))
    with (folder/'validation.log').open('ab') as log:
        sp.run([str(exe.with_name('solidcraft.exe')),'--cli','run',str(script),'--in',str(src),'--quiet','--results','--json-out',str(report)],cwd=src.parent,stdout=log,stderr=log,timeout=55,check=True,creationflags=sp.CREATE_NO_WINDOW)
    result=read(report)
    if len(result)!=len(cmds):return {'error':'Incomplete joint drive output.'}
    return assess(result)
