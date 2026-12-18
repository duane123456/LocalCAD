import unittest
import numpy as np
from connection_solver import resolve
from connection_plan import register
from layout_check import inspect
class FaceTest(unittest.TestCase):
 def setUp(self):
    self.parts=[];self.ports={}
    self.add(id='A',shape='box',size=[100,90,20])
 def add(self,**kw):
    u,p=resolve(kw,self.parts,self.ports,{})
    self.parts.append(u);self.ports[u['id']]=p
    return p
 def on(self,**kw):
    return self.add(**dict(dict(id='B',parent='A',shape='box',connect='face',size=[18,12,40],side='W+',offset_mm=[10,-4]),**kw))
 def test_offset(self):
    p=self.on()
    self.assertEqual(p['origin'],[10,-4,20])
    self.assertEqual(inspect(self.parts)['bounds']['B'],[1,-10,20,19,2,60])
 def test_faces(self):
    for side in ['U+','U-','V+','V-','W+','W-']:
        self.setUp()
        p=self.on(side=side,angle_deg=26,tilt_deg=-18)
        self.assertTrue(inspect(self.parts)['clear'])
        self.assertAlmostEqual(np.linalg.det(p['frame']),1)
        self.assertEqual(register(self.ports,self.parts)['B']['connect'],['face'])
 def test_chain(self):
    p=self.on(angle_deg=32,tilt_deg=22)
    q=self.on(id='C',parent='B',offset_mm=[0,0])
    np.testing.assert_allclose(q['origin'],np.array(p['origin'])+np.array(p['frame'])[:,2]*40)
    self.assertTrue(inspect(self.parts)['clear'])
    self.assertFalse(inspect(self.parts,[100,90,70])['clear'])
 def test_overlap(self):
    self.on(angle_deg=33)
    self.on(id='C',angle_deg=75)
    self.assertFalse(inspect(self.parts)['clear'])
 def test_invalid(self):
    for kw in (dict(offset_mm=[60,7]),dict(tilt_deg=90),dict(angle_deg=float('nan')),dict(connect='U+'),dict(side='X+')):
        with self.assertRaises(ValueError):self.on(**kw)
 def test_round(self):
    self.add(id='B',parent='A',shape='round',profile=[[16,4]],side='V+',connect='face')
    self.assertEqual(inspect(self.parts)['bounds']['B'],[-8,45,2,8,49,18])
    with self.assertRaises(ValueError):self.on(id='C',parent='B',side='U+')
 def test_stepped(self):
    self.add(id='Step',shape='round',parent='A',connect='face',side='W+',profile=[[16,6],[9,8]],offset_mm=[20,-10])
    self.assertEqual(inspect(self.parts)['bounds']['Step'],[12,-18,20,28,-2,34])
    self.on(parent='Step',size=[4,4,12],offset_mm=[0,0])
    self.assertTrue(inspect(self.parts)['clear'])
 def test_overhang(self):
    with self.assertRaises(ValueError):self.on(offset_mm=[54,0])
 def test_axis_fields(self):
    from face_placement import proposal
    raw=dict(side='U-',offset_a_mm=-23,offset_b_mm=0,angle_deg=-20,tilt_deg=-12,width_mm=8,depth_mm=9,reach_mm=30,shape='box',steps=[],decision='propose')
    p=self.add(**proposal(raw,dict(id='New',parent='A')))
    self.assertEqual(p['origin'],[-50,-23,10])
    self.assertTrue(inspect(self.parts)['clear'])

 def test_reverse_axis(self):
    self.on(side='W-',offset_mm=[0,0])
    menu=register(self.ports,self.parts)['B']['face_normal_world']
    self.assertEqual(menu['W+'],'Z-')
    self.assertNotIn('W-',menu)
 def test_partial_face(self):
    self.on(side='W+',offset_mm=[46,0])
    self.assertIn('W-',register(self.ports,self.parts)['B']['face_normal_world'])
