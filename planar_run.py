"""Local planar assembly bench. Archive each proposal and check CAD before launching physics."""
from pathlib import Path
import json,os,subprocess as sp,sys
import numpy as np
from subsystem_cad import compile_unit,native,world,require
from engine import Engine,read,save
from planar_fit import resolve_plates
RUNTIME=os.environ.get('LOCALCAD_CAD_PYTHON',sys.executable)
from funcad_evidence import cycles

ROOT=Path(__file__).resolve().parent
CHRONO=Path(os.environ.get('LOCALCAD_CHRONO_PYTHON',sys.executable)).resolve()
PHYS=CHRONO.parent

def build(d,plan):
    code=[]
    for i,q in enumerate(plan['parts']):
        part=compile_unit(dict(id=q['id'],kind='base',needs=[]),dict(parts=[q]),{})[0]
        if i:part=part.replace('"grounded":true','"grounded":false')
        code.append(part)
    for i,(kind,a,b,pt,axis) in enumerate(plan['joints']):
        source='group_'+a
        kw=dict(type=kind,a=source,b='group_'+b,at=dict(occurrence=source,point=pt,z=axis),
                name='Drive' if not i else 'Pivot'+str(i))
        code.append('joint.as_built('+json.dumps(kw)+');')
    e=Engine(d)
    try:
        require(not native(e,'inspect_design').get('bodies'),'Expected a fresh document')
        native(e,'run_script',source='\n'.join(code))
        info=native(e,'inspect_design',measure=True,limit=100)
        save(d/'geometry.json',info)
        require(sorted(b['name'] for b in info['bodies'])==sorted(p['id'] for p in plan['parts']),'Body coverage mismatch')
        native(e,'save',path='result.sc',overwrite=False)
        native(e,'export',path='result.step',format='step')
    finally:e.close()


def sweep(d,plan):
    e=Engine(d)
    try:
        native(e,'open',path='result.sc')
        def cmd(id,**params):return native(e,'call_command',id=id,params=params)
        js=cmd('joint.list');save(d/'joints.json',js)
        require(len(js['joints'])==len(plan['joints']) and not js.get('floating'),'Missing or floating joints')
        solved=cmd('joint.solve')
        require(not solved.get('conflicts') and not solved.get('errors'),'Unsolved assembly')
        s=cmd('joint.sweep',**{'joint':'Drive','from':0,'to':360,'step':2,'budget_s':60})
        save(d/'sweep.json',s)
        angles=[row['value'] for row in s['samples']]
        count=len(plan['parts'])
        require(not any(s.get(k) for k in ('error','budget_exceeded','stopped_by','touching_at_start'))
                and s.get('stopped_at') is None and s['pairs']==count*(count-1)//2
                and len(angles)==181 and np.allclose(angles,np.arange(0,361,2),atol=1e-6),
                f"Sweep incomplete at {s.get('stopped_at')} degrees, {s.get('stopped_by')}")
        def pose():return {k[1]:np.array(v) for k,v in world(cmd('component.list',compact=True,bodies=True)).items()}
        first=pose()
        require(set(first)=={p['id'] for p in plan['parts']},'Missing transformation')
        states=[];ground=plan['parts'][0]['id']
        for deg in range(0,361,6):
            res=cmd('joint.drive',joint='Drive',value=deg)
            require(not any(res.get(k) for k in ('conflicts','errors','stopped_by_loop','held','stopped_by_contact'))
                    and abs(res['values'][0]['value']-deg)<.001,'Failed input rotation')
            current=pose()
            T={k:current[k]@np.linalg.inv(v) for k,v in first.items()}
            require(np.max(abs(T[ground]-np.eye(4)))<.001,'Base moved')
            if deg==360:require(all(np.max(abs(v-np.eye(4)))<.005 for v in T.values()),'Loop did not close')
            outputs={}
            for kind,a,b,pt,axis in plan['joints']:
                if kind=='revolute':
                    require(np.linalg.norm((T[a]-T[b])@np.array(pt+[1]))<.005,'Pin joint opened')
                else:
                    move=T[b].copy();ix=axis.index(1)
                    outputs[b]=float(move[ix,3]);move[ix,3]=0
                    require(np.max(abs(move-np.eye(4)))<.001,'Carriage left axis')
            states.append(dict(angle=deg,outputs=outputs,transforms={k:v.tolist() for k,v in T.items()}))
        save(d/'motion.json',states)
        for g in plan['guides']:
            v=[r['outputs'][g['body']] for r in states]
            require(abs(min(v)-g['low'])<.02 and abs(max(v)-g['high'])<.02 and
                    cycles(v,g['high']-g['low']-.02,.02)==1,f"Guide limits {g['low'],g['high']}, measured {min(v),max(v)}")
    finally:e.close()


def run(d,design,density=2700,expected_stroke=None):
    d=Path(d).resolve()
    d.mkdir(parents=True,exist_ok=False)
    save(d/'design.json',design)
    plan=resolve_plates(design)
    save(d/'proposal.json',plan)
    require(not plan['clearance_errors'],str(plan['clearance_errors']))
    require(plan['guides'] and np.isfinite(density) and density>0,'Need a guided output and material density')
    if expected_stroke is not None:
        require(len(plan['guides'])==1 and abs(plan['guides'][0]['high']-plan['guides'][0]['low']-expected_stroke)<.001,
                'Guide stroke does not match the brief')
    from planar_tool import _guide_samples
    _guide_samples(plan['resolved_design'], plan)
    save(d/'interpose.json',plan['interpose'])
    require(plan['interpose']['clear'],str(plan['interpose']['violations'][:2]))
    build(d,plan)
    sweep(d,plan)
    sp.run([RUNTIME,'-X','utf8',ROOT/'planar_measure.py',d,str(density)],check=True,timeout=120)
    env=os.environ.copy()
    env['PATH']=os.pathsep.join([str(PHYS),str(PHYS/'Library/bin'),env['PATH']])
    trials=[]
    for n in (1440,2880):
        sp.run([CHRONO,'-X','utf8',ROOT/'planar_physics.py',d,str(n)],env=env,check=True,timeout=120)
        sim=read(d/f'physics-{n}.json')
        require(sim['result']['passed'],'Dynamics failed')
        trials.append(sim['result'])
        for g in plan['guides']:
            k=g['body']
            errors=[abs(p['outputs'][k]-sim['samples'][i*n//60]['mm'][k])
                    for i,p in enumerate(read(d/'motion.json'))]
            require(max(errors)<.05,'CAD and dynamics disagree on position: '+k)
    for g in plan['guides']:
        a,b=[r['output'][g['body']]['stroke'] for r in trials]
        require(abs(a-b)<.005,'Stroke did not converge')
    save(d/'verified-motion.json',dict(dynamics=trials,interpose=plan['interpose'],adjustments=plan['adjustments'],
        guides=read(d/'measured.json')['measured_guides'],sweep_samples=181,pose_checks=61))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('design',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--density',type=float,default=2700)
    p.add_argument('--stroke',type=float)
    args=p.parse_args()
    run(args.output,read(args.design),args.density,args.stroke)
