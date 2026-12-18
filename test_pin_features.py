import unittest
from pin_features import compile_joints

class PinCompilation(unittest.TestCase):
    def setUp(self):
        self.request=dict(parts=[dict(id='P',boxes=[[-6,-6,-5,7,6,0]]),
                                 dict(id='Q',boxes=[[-5,-5,1,5,5,8]])],
                          joints=[['pin','P','Q','P',0,0,4,.15]])
    def test_matching(self):
        p=compile_joints(self.request)
        self.assertEqual(p['parts'][0]['ops'][-1],['join','cyl',0,0,0,4,8,'Z'])
        self.assertEqual(p['parts'][1]['ops'][-1],['cut','cyl',0,0,0,4.3,9,'Z'])
        self.assertEqual(p['pivots'][0]['engagement_mm'],7)
    def test_downward(self):
        self.request['joints'][0][3]='Q'
        p=compile_joints(self.request)
        self.assertEqual(p['parts'][1]['ops'][-1],['join','cyl',0,0,-5,4,6,'Z'])
        self.assertEqual(p['parts'][0]['ops'][-1][0],'cut')
    def test_edge_breakout(self):
        self.request['joints'][0][4]=3
        with self.assertRaises(ValueError):compile_joints(self.request)
    def test_duplicate(self):
        self.request['joints']*=2
        with self.assertRaises(ValueError):compile_joints(self.request)
    def test_interference(self):
        self.request['parts'][1]['boxes'][0][2]=-2
        with self.assertRaises(ValueError):compile_joints(self.request)
    def test_bad_donor(self):
        self.request['joints'][0][3]='Z'
        with self.assertRaises(ValueError):compile_joints(self.request)
