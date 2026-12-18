import unittest
from unittest.mock import patch
import numpy as np
from funcad_evidence import slider_cycle, pair_error, cycles


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.frames=[]
        for i,x in enumerate([0,1,2,3,4,3,2,1,0]):
            if i:self.frames.append(dict(moved=True))
            t=np.eye(4);t[0,3]=float(x)
            self.frames.append({(0,'fixed'):np.eye(4),(1,'part'):t})
    def measure(self):
        with patch('motion_bodies.world',side_effect=lambda row:row):
            return slider_cycle(self.frames,{'part'},[1,0,0],4)
    def test_negative_travel(self):
        for row in self.frames[::2]:row[1,'part'][0,3]*=-1
        with patch('motion_bodies.world',side_effect=lambda row:row):
            self.assertEqual(slider_cycle(self.frames,{'part'},[1,0,0],-4)[0]['stroke_mm'],4)
    def test_return(self):
        self.assertEqual(self.measure()[0]['cycles'],1)
        self.assertEqual(cycles([0,2,0,2,0],2,.01),2)
    def test_short(self):
        self.frames[8][1,'part'][0,3]=3.9
        with self.assertRaises(ValueError):self.measure()
    def test_held(self):
        self.frames[-2]['held']=['failed']
        with self.assertRaises(ValueError):self.measure()
    def test_missing_return(self):
        self.frames=self.frames[:9]
        with self.assertRaises(ValueError):self.measure()
    def test_wrong_direction(self):
        self.frames[12][1,'part'][2,3]=1
        with self.assertRaises(ValueError):self.measure()
    def test_base_drift(self):
        self.frames[14][0,'fixed'][0,3]=.1
        with self.assertRaises(ValueError):self.measure()
    def test_does_not_return_home(self):
        self.frames[-1][1,'part'][0,3]=.03
        with self.assertRaises(ValueError):self.measure()


class PairTests(unittest.TestCase):
    def setUp(self):
        self.p=dict(pin_on_parent=True,pin_diameter_mm=7,radial_gap_mm=.2,overlap_mm=4,
                    offset_mm=0,angle_rad=0)
        self.obs=dict(pin='p',pin_diameter_mm=7,engagement_mm=4,clearance_mm=.2)
    def check(self,**kwargs):
        return pair_error([dict(self.p,**kwargs)],dict(mate='p',gap_mm=.2),self.obs)
    def test_two_sources_agree(self):self.assertIsNone(self.check())
    def test_no_pair(self):self.assertIsNotNone(pair_error([],{},None))
    def test_mismatch(self):self.assertIsNotNone(self.check(pin_on_parent=False))
    def test_too_short(self):self.assertIsNotNone(self.check(overlap_mm=3.5))
    def test_wide_gap(self):self.assertIsNotNone(self.check(radial_gap_mm=.6))
    def test_offset(self):self.assertIsNotNone(self.check(offset_mm=.25))
    def test_tilt(self):self.assertIsNotNone(self.check(angle_rad=.02))
