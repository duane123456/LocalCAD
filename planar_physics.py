"""Local PyChrono rigid-body bench. SI internally. Drive one hinge and resist translating outputs."""
import json,math,sys
from pathlib import Path
import numpy as np
import pychrono as ch
from funcad_evidence import cycles


def simulate(d,rate=.5,damping=20.,steps=1440):
    if not (0<rate<=10 and 0<damping<=1e4 and steps>=360 and steps%360==0):
        raise ValueError('Invalid rate, resistance or sampling interval')
    data=json.loads((d/'measured.json').read_text())
    sysc=ch.ChSystemNSC()
    V=ch.ChVector3d
    sysc.SetGravitationalAcceleration(V(0,0,-9.81))
    solver=ch.ChSolverSparseQR()
    sysc.SetSolver(solver)
    bodies={};com={};pins=[];loads={};forest={}
    def root(k):
        while forest[k]!=k:k=forest[k]
        return k
    def arr(v):return np.array([v.x,v.y,v.z])
    for k,b in data['parts'].items():
        forest[k]=k
        t=ch.ChBody();t.SetPos(V(*b['com']));t.SetMass(b['mass'])
        I=np.asarray(b['inertia'])
        if b['mass']<=0 or min(np.linalg.eigvalsh(I))<=0:raise ValueError('Invalid mass properties')
        t.SetInertiaXX(V(*I.diagonal()))
        t.SetInertiaXY(V(I[0,1],I[0,2],I[1,2]))
        t.SetFixed(k==data['joints'][0][1]);sysc.AddBody(t)
        bodies[k]=t;com[k]=np.array(b['com'])
    links=[];motor=None
    for n,(kind,a,b,pt,axis) in sorted(enumerate(data['joints']),key=lambda q:q[1][0]!='slider'):
        at=V(*(np.array(pt)*.001))
        rot=ch.QuatFromVec2Vec(V(0,0,1),V(*axis))
        frame=ch.ChFramed(at,rot)
        if kind=='slider':
            joint=ch.ChLinkLockPrismatic()
            loads[b]=(bodies[b].AddAccumulator(),np.array(axis,float))
        elif kind=='revolute':
            pins.append((a,b,at))
            if n==0:
                joint=motor=ch.ChLinkMotorRotationSpeed()
                motor.SetSpeedFunction(ch.ChFunctionConst(2*math.pi*rate))
            elif root(a)==root(b):
                # Planar loop already constrains Z and orientation. Only in-plane closure remains.
                joint=ch.ChLinkMateGeneric()
                joint.SetConstrainedCoords(True,True,False,False,False,False)
            else:joint=ch.ChLinkLockRevolute()
        else:raise ValueError(kind)
        forest[root(b)]=root(a)
        joint.Initialize(bodies[b],bodies[a],frame);sysc.AddLink(joint)
        links.append(joint)
    if motor is None or len({root(k) for k in bodies})!=1 or not loads:raise ValueError('Incomplete mechanism')
    records=[];max_error=0.;forces=[];torques=[]
    dt=1/(rate*steps)
    for i in range(steps*2+1):
        for k,(idx,axis) in loads.items():
            body=bodies[k];body.EmptyAccumulator(idx)
            resistance=-damping*(arr(body.GetPosDt())@axis)
            body.AccumulateForce(idx,V(*(resistance*axis)),body.GetPos(),False)
            if i>=steps:forces.append(abs(resistance))
        if i>=steps:
            torques.append(abs(motor.GetMotorTorque()))
            shifts={k:float(1000*(arr(bodies[k].GetPos())-com[k])@axis) for k,(_,axis) in loads.items()}
            records.append(dict(deg=math.degrees(motor.GetMotorAngle()),mm=shifts))
        for a,b,p in pins:
            def now(k):return arr(bodies[k].TransformPointLocalToParent(p-V(*com[k])))
            max_error=max(max_error,float(np.linalg.norm(now(a)-now(b))*1000))
        if i<2*steps:sysc.DoStepDynamics(dt)
    if not np.isfinite(forces+torques+[max_error]).all():raise ValueError('Unstable dynamics')
    degrees=records[-1]['deg']-records[0]['deg']
    ok=abs(degrees-360)<.1 and max_error<.05 and max(forces)>1e-6
    results={}
    for g in data['guides']:
        k=g['body'];signal=np.array([r['mm'][k] for r in records])
        low=float(signal.min());high=float(signal.max())
        count=cycles(signal,g['high']-g['low']-.05,.05)
        error=float(abs(signal[-1]-signal[0]))
        results[k]=dict(low=low,high=high,stroke=high-low,return_error_mm=error,cycles=count)
        ok=ok and count==1 and error<.05 and abs(low-g['low'])<.05 and abs(high-g['high'])<.05
    result=dict(passed=bool(ok),rate_rps=rate,steps_per_turn=steps,viscous_ns_per_m=damping,
        peak_drag_N=max(forces),peak_input_torque_Nm=max(torques),rotation_deg=degrees,
        peak_joint_error_mm=max_error,output=results,assumed_density_kg_m3=data['density'],
        scope='Ideal joints and rigid bodies. Second turn after one startup turn. No contact, friction, retention or strength simulation.')
    (d/f'physics-{steps}.json').write_text(json.dumps(dict(result=result,samples=records),allow_nan=False))
    return result


if __name__=='__main__':
    print(json.dumps(simulate(Path(sys.argv[1]),steps=int(sys.argv[2])),allow_nan=False))
