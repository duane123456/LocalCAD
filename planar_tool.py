"""Hermes runs with its own Python. Keep all CAD and dynamics dependencies in their local workers."""
import sys,os,json,subprocess as sp,time
from pathlib import Path
from engine import read,save

description=('Test a candidate planar plate linkage in a separate local SolidCraft document. '
    'Does not edit the active model. Units mm. plates=[[id,level,thickness,xMargin,yMargin],...] '
    'around joint centres. Fixed base first at level 0. Others have positive integer levels. '
    'joints=[["pin",a,b,pinOwner,x,y,diameter,radialGap],...,["slider",base,body,"X" or "Y",low,high,sideGap,railWidth]]. '
    'First pin on base drives a full turn. Start at zero slider position. Minimum side gap 0.2 mm. '
    'Optional free_guides lists slider body IDs allowed to move along travel AND resize connected links for clearance. '
    'Returns actual adjustments, measured fits and ideal dynamics or a failure. Pause for feedback after four failures.')
params=dict(plates=dict(type='array',items=dict(type='array')),joints=dict(type='array',items=dict(type='array')),
            free_guides=dict(type='array',items=dict(type='string')),full_turns=dict(type='array',items=dict(type='integer')))

def check_candidate(root,args):
    folder=Path(root)/'planar-candidates'
    d=folder/str(time.time_ns())
    try:
        if sum(not (p/'verified-motion.json').is_file() for p in folder.glob('*') if p.is_dir())>=4:
            return json.dumps(dict(paused=True,reason='Ask the user for feedback before starting a new batch.'))
        worker=os.environ.get('LOCALCAD_CHECK_PYTHON',sys.executable)
        if not worker:raise RuntimeError('Launch from the LocalCAD controller to enable the simulation environment')
        folder.mkdir(parents=True,exist_ok=True)
        source=folder/(d.name+'.json')
        save(source,args)
        result=sp.run([worker,'-X','utf8',Path(__file__).with_name('planar_run.py'),source,d],
                     stdin=sp.DEVNULL,capture_output=True,timeout=480,creationflags=sp.CREATE_NO_WINDOW)
        if result.returncode:
            lines=result.stderr.decode('utf8','replace').strip().splitlines()
            raise RuntimeError(lines[-1] if lines else 'Worker stopped before verification')
        return json.dumps(dict(candidate=d.name,active_model_changed=False,report=read(d/'verified-motion.json')))
    except (KeyError,TypeError,IndexError,ArithmeticError,ValueError,RuntimeError,OSError,sp.SubprocessError) as exc:
        why=str(exc)[:500]
        if (d/'pivot-report.json').exists():
            why=str(read(d/'pivot-report.json').get('errors') or why)[:500]
        return json.dumps(dict(candidate=d.name,passed=False,reason=why))
