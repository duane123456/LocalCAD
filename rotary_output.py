"""Measure a coaxial stock output and split a rigid vendor representation at a round section."""
import json,sys,hashlib,math
from pathlib import Path
import numpy as np
import cadquery as cq
from verify_interfaces import read,measured_bounds,find_cyl,cylinder_faces

def need(ok,message):
    if not ok:raise ValueError(message)

def orient(path,u):
    need(hashlib.sha256(path.read_bytes()).hexdigest()==u['stock_sha'],'Stock differs from surveyed file')
    s,=cq.importers.importStep(str(path)).solids().vals()
    R=np.array(u['rotation']).reshape(3,3)
    need(np.allclose(R.T@R,np.eye(3)) and abs(np.linalg.det(R)-1)<1e-8,'Invalid stock pose')
    from OCP.gp import gp_Trsf
    t=gp_Trsf()
    t.SetValues(*np.column_stack([R,u['translation']]).ravel())
    return s.transformShape(cq.Matrix(t))

def slot(s,dims):
    # The supported port has a single straight, centred keyseat opening in +Z.
    dia,l,r=dims['journal']
    faces=[]
    for f in s.Faces():
        if f.geomType()!='PLANE':continue
        a,y,z,b,Y,Z=measured_bounds(f)
        if a>=l and b<=r and b>a+.01:
            faces.append((a,y,z,b,Y,Z,np.array(f.normalAt().toTuple())))
    candidates=[]
    for a,y,z,b,Y,Z,n in faces:
        if not (0<z<dia/2 and abs(Z-z)<1e-5 and n[2]>.99999 and abs(y+Y)<1e-5 and y<0<Y):continue
        walls=[]
        for u,v,w,U,V,W,normal in faces:
            if abs(w-z)<1e-5 and W>w and abs(v-V)<1e-5 and abs(abs(v)-Y)<1e-5 and normal[1]*v<0:
                walls.append((v,u,U))
        if len(walls)!=2 or walls[0][0]*walls[1][0]>=0:continue
        start=max(w[1] for w in walls);end=min(w[2] for w in walls)
        if end<=start or a<=l+.1:continue
        cut=(a+l)/2
        candidates.append(dict(width=Y-y,floor=z,straight=[start,end],split=cut))
    if len(candidates)!=1:return None
    return {k:([round(float(n),6) for n in v] if isinstance(v,list) else round(float(v),6)) for k,v in candidates[0].items()}

def divide(path,stock,out):
    s=orient(path,stock['unit'])
    port=slot(s,stock['dimensions'])
    need(port and port==stock['dimensions']['keyseat'],'No matching straight keyseat')
    x=port['split'];dia=stock['dimensions']['journal'][0]
    length=max(s.BoundingBox().DiagonalLength,abs(x))*2
    tool=cq.Solid.makeBox(length,2*length,2*length,(x,-length,-length))
    fixed,=s.cut(tool).Solids()
    output,=s.intersect(tool).Solids()
    v,fv,ov=[p.Volume(1e-7) for p in (s,fixed,output)]
    need(all(p.isValid() for p in (fixed,output)) and abs(v-fv-ov)<.01,'Stock split loses material')
    for k,p in [('Housing',fixed),('Output',output)]:
        seam=[f for f in p.Faces() if all(abs(measured_bounds(f)[i]-x)<1e-6 for i in (0,3))]
        need(len(seam)==1 and abs(seam[0].Area()-math.pi*dia**2/4)<.001 and
             abs(seam[0].Center().y)+abs(seam[0].Center().z)<.0001,'Non-circular seam')
        cq.exporters.export(p,str(out/(k+'.step')))
    (out.parent/'partition.json').write_text(json.dumps(dict(split=x,volumes=[fv,ov],original=v,port=port)))



if __name__ == "__main__":
    project = Path(sys.argv[1])
    data = read(project.parent / "survey-input.json")
    name = data["unit"]["stock"]
    need(Path(name).name == name and Path(name).suffix.lower() in (".stp",".step"), "Invalid stock file")
    divide(project / name, data, project)
