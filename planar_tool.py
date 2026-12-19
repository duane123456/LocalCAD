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


import math
import numpy as np
from subsystem_cad import require, num

def _interpose(plan, ids, anchors, ways, cols, pins, states, solve):
    """Bound chord errors in the same joint equations used to solve the midpoints."""
    from functools import lru_cache
    from itertools import combinations
    from motion_trace import adaptive_sweep, planar_rotation
    parts = {}
    owners = {}
    ignore = {}
    for k, boxes in plan["stock"].items():
        for i, box in enumerate(boxes):
            name = k if not i else f"{k}#rail{i}"
            parts[name] = box
            owners[name] = k
    for idx, row in enumerate(plan["pivots"]):
        owner = row["donor"]
        receiver = row["mate"] if row["id"] == owner else row["id"]
        k = f"{owner}#pin{idx}"
        x, y, _ = row["pivot"]
        z = plan["stock"][receiver][0]
        bed = plan["stock"][owner][0]
        parts[k] = [x, y, min(bed[5], z[2]), row["diameter_mm"]/2, max(bed[2], z[5])]
        # A pin occupies the matching bore. The seat and radial allowance
        # are checked when compiling the joint and again on measured STEP.
        owners[k] = owner
        ignore[k] = receiver
    pairs = [(i,j) for i,j in combinations(parts,2)
             if owners[i] != owners[j] and ignore.get(i)!=j and ignore.get(j)!=i
             and parts[i][-1] > parts[j][2] and parts[j][-1] > parts[i][2]]
    angles = [cols[k]+2 for k in ids[1:] if k not in ways]
    n = len(states[0][0])
    # Second derivative bounds for the two pin residuals per connection.
    curvature = np.zeros((len(pins)*2+1, n))
    for i,(a,b,p) in enumerate(pins):
        for k in (a,b):
            if k != ids[0] and k not in ways:
                curvature[2*i:2*i+2, cols[k]+2] = np.linalg.norm(p-anchors[k])

    def poses(deg):
        if deg not in states:
            prior = max(t for t in states if t < deg)
            states[deg] = solve(deg, states[prior][0].copy())
        x = states[deg][0]
        matrices = {ids[0]: np.eye(4)}
        for k,c in cols.items():
            if k in ways:
                mat = np.eye(4)
                mat[ways[k],3] = x[c]
            else:
                mat = planar_rotation(math.degrees(x[c+2]),anchors[k])
                mat[:2,3] += x[c:c+2]
            matrices[k] = mat
        return {k:matrices[v] for k,v in owners.items()}

    @lru_cache(None)
    def local_bound(a,b):
        x, jac = states[a]
        end = abs(states[b][0]-x)
        inverse = abs(np.linalg.pinv(jac))
        coeff = inverse @ curvature
        # Seek an invariant box for displacement about the left endpoint.
        # Taylor's remainder is bounded componentwise by C @ radius**2 / 2.
        # Strict contraction in this box rules out switching solution branches.
        noise = inverse.sum(axis=1)*2.e-8 + 1.e-10
        affine = inverse[:,-1]*math.radians(b-a) + noise
        radius = 1.2*np.maximum(end,affine)
        for _ in range(12):
            remainder = coeff @ (radius**2)
            if np.all(affine+.5*remainder < radius) and np.all(remainder < .99*radius):
                # Linear terms cancel when subtracting the endpoint chord.
                return radius, remainder+2*noise
            if np.max(radius[angles]) > 2:
                break
            radius = np.maximum(radius,1.15*(affine+remainder))
        return None

    def pad(name,a,b):
        k = owners[name]
        if k==ids[0]:
            return 0.
        limits = local_bound(a,b)
        if limits is None:
            return 1.e12  # force subdivision or an unresolved report
        radius,err = limits
        c = cols[k]
        if k in ways:
            return float(err[c])
        box = parts[name]
        r = (math.dist(box[:2],anchors[k]) if len(box)==5 else
             max(math.dist((x,y),anchors[k]) for x in (box[0],box[3]) for y in (box[1],box[4])))
        return float(np.linalg.norm(err[c:c+2])+r*(err[c+2]+radius[c+2]**2))

    return adaptive_sweep(parts,poses,range(0,361,2),deviation=pad,pairs=pairs,gap=.2)


def _guide_samples(design, plan=None):
    plates=design['plates'];links=design['joints']
    require(2<=len(plates)<=24 and 1<=len(links)<=48,'Invalid mechanism size')
    ids=[r[0] for r in plates]
    require(len(set(ids))==len(ids) and links[0][:2]==['pin',ids[0]],'Need a grounded drive')
    # Every free plate has XY translation at its first pin and a rotation about that point.
    # Guided plates instead have only one unknown, signed translation along their axis.
    ways={};anchors={};pins=[]
    for kind,a,b,*values in links:
        require(a in ids and b in ids and a!=b,'Unknown joint endpoint')
        if kind=='slider':
            require(a==ids[0] and b not in ways and values[0] in ('X','Y'),'Invalid fixed guide')
            ways[b]='XY'.index(values[0])
        else:
            require(kind=='pin' and len(values)==5,'Expected a pin or guide')
            pt=np.array([num(values[1]),num(values[2])],float)
            for k in (a,b):anchors.setdefault(k,pt)
            pins.append((a,b,pt))
    require(ways and len(anchors)==len(ids) and links[0][2] not in ways,'Missing datum or driven body constrained to a guide')
    cols={};n=0
    for k in ids[1:]:
        cols[k]=n
        n+=1 if k in ways else 3
    require(2*len(pins)+1>=n,'Underconstrained mechanism. Add independent physical constraints.')
    drive=cols[links[0][2]]+2
    J=np.zeros((2*len(pins)+1,n))
    J[-1,drive]=1.
    x=np.zeros(n);res=np.zeros(len(J));samples=[]
    def solve(deg, x):
        for _ in range(20):
            res.fill(0)
            for i,(a,b,p) in enumerate(pins):
                j=2*i
                for k,sign in ((a,1),(b,-1)):
                    if k==ids[0]:continue
                    c=cols[k]
                    if k in ways:
                        res[j+ways[k]]+=sign*x[c]
                        J[j+ways[k],c]=sign
                    else:
                        dx,dy=p-anchors[k]
                        u,v=math.cos(x[c+2]),math.sin(x[c+2])
                        rx,ry=dx*u-dy*v,dx*v+dy*u
                        res[j]+=sign*(x[c]+rx-dx)
                        res[j+1]+=sign*(x[c+1]+ry-dy)
                        J[j,c]=J[j+1,c+1]=sign
                        J[j,c+2]=-sign*ry;J[j+1,c+2]=sign*rx
            res[-1]=x[drive]-math.radians(deg)
            if np.max(abs(res))<1.e-8:
                require(np.linalg.matrix_rank(J)==n,f'Ambiguous motion near {deg} degrees. Check freedom at joints.')
                break
            x+=np.linalg.lstsq(J,-res,rcond=None)[0]
        else:raise ValueError(f'Joint loop could not close near {deg} degrees. Check pivot locations and travel.')
        return x,J.copy()
    states={}
    for deg in range(0,361,2):
        x,jac=solve(deg,x.copy())
        states[deg]=(x,jac)
        samples.append(x.copy())
    if plan is not None:
        plan["interpose"]=_interpose(plan,ids,anchors,ways,cols,pins,states,solve)
    result={}
    for k in ways:
        v=np.array(samples)[:,cols[k]]
        require(abs(v[-1])<.001,k+' did not return to its start')
        result[k]=v
    return result



def screen_candidate(payload, stroke=None, brief=""):
    """Return the last completed stage plus a bounded, machine-readable critique."""
    from schemas import validate_design_payload, normalized, topology_errors
    from feedback import repair_feedback
    from layout_check import inspect, size_limit
    from planar_fit import resolve_plates
    from funcad_evidence import cycles
    ok, errors = validate_design_payload(payload)
    if not ok:
        return "invalid", repair_feedback("schema", errors)
    design = normalized(payload)
    faults = topology_errors(design)
    if faults:
        return "schema_valid", repair_feedback("topology", faults)
    stage = "topology"
    measures = {}
    try:
        plan = resolve_plates(design)
        measures["adaptive"] = plan.get("adaptive", [])[:3]
        if plan["clearance_errors"]:
            return stage, repair_feedback("clearance", plan["clearance_errors"], **measures)
        units = [dict(p, kind="base", needs=[]) for p in plan["parts"]]
        layout = inspect(units, limit=size_limit(brief))
        if layout["errors"]:
            return stage, repair_feedback("layout", layout["errors"], **measures)
        stage = "tier1_layout"
        if stroke is not None:
            require(len(plan["guides"]) == 1, "A stroke target needs exactly one guide")
        samples = _guide_samples(plan["resolved_design"],plan)
        measures["adaptive"].append(plan["interpose"])
        if not plan["interpose"]["clear"]:
            return stage,repair_feedback("interpose",plan["interpose"]["violations"], **measures)
        for g in plan["guides"]:
            body = g["body"]
            v = samples[body]
            low, high = float(min(v)), float(max(v))
            measured = high-low
            target = g["high"]-g["low"] if stroke is None else stroke
            measures[body] = dict(low_mm=low, high_mm=high, stroke_mm=measured,
                                  target_mm=target, side_gaps_mm=g["measured_gaps"])
            require(abs(g["high"]-g["low"]-target)<.001,
                    f"{body} guide range {g['high']-g['low']:g} mm differs from target {target:g} mm")
            require(max(abs(low-g["low"]),abs(high-g["high"]))<.02,
                    f"{body} reaches [{low:g}, {high:g}] mm outside declared limits")
            require(cycles(v, max(.001,target-.02), .02)==1,
                    f"{body} needs one complete cycle over {target:g} mm")
        return "funcad_evidence", repair_feedback("screen", [], **measures)
    except (ValueError, KeyError, ArithmeticError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        return stage, repair_feedback("motion" if stage=="tier1_layout" else "layout", [str(exc)], **measures)
