import unittest
from axial_chain import compile_chain

class ChainTests(unittest.TestCase):
    def setUp(self):
        self.parts=[
            dict(id='Pin',kind='base',function='Support',start_mm=-2,profile=[[12,2],[6,21]],bore_mm=0),
            dict(id='Bush',kind='slider',function='Translate',parent='Pin',start_mm=.5,profile=[[10,8]],bore_mm=6.5,travel_mm=10),
            dict(id='Retainer',kind='rigid',function='Capture',parent='Pin',start_mm=19,profile=[[11,2]],bore_mm=6)]
    def compile(self):
        return compile_chain(dict(axis='Y',parts=self.parts),'Fit within 15 x 25 x 15 mm','test',stroke=10,radial=.25,stop_gap=.5)
    def test_valid(self):
        from mate_contract import expected
        plan,ports,_=self.compile()
        m=expected(plan,ports)['units']['Bush']
        self.assertEqual(m['stop_gap_mm'],.5)
        self.assertEqual(m['bearing']['engagement'],8)
        self.assertEqual(m['axis'],[0,1,0])
    def test_air_gap(self):
        self.parts[2]['bore_mm']=6.01
        with self.assertRaisesRegex(ValueError,'contacting face'):self.compile()
    def test_no_shoulder(self):
        self.parts[2]['profile']=[[6.4,2]]
        with self.assertRaisesRegex(ValueError,'upper physical stop'):self.compile()
    def test_short(self):
        self.parts[0]['profile'][1][1]=18
        with self.assertRaisesRegex(ValueError,'constant guide'):self.compile()
    def test_actual_gap(self):
        self.parts[1]['bore_mm']=6.6
        with self.assertRaisesRegex(ValueError,'radial gap'):self.compile()
    def test_phantom_limit(self):
        self.parts.pop()
        with self.assertRaisesRegex(ValueError,'upper physical stop'):self.compile()
    def test_stop_feedback(self):
        self.parts[2]['start_mm']=19.3
        with self.assertRaisesRegex(ValueError,'gap 0.8 mm, required 0.5'):self.compile()
    def test_siblings(self):
        self.parts.append(dict(self.parts[2],id='Second',start_mm=20.99))
        with self.assertRaisesRegex(ValueError,'overlaps'):self.compile()
    def test_rounding(self):
        self.parts[1]['travel_mm']=sum([.1]*100)
        self.compile()
    def test_recess(self):
        from test_placement import FaceTest
        t=FaceTest();t.setUp()
        t.parts[0]['ops'].append(['cut','box',-12,-12,15,24,24,10])
        t.on(side='U+',offset_mm=[0,0])
        with self.assertRaisesRegex(ValueError,'sampled support'):t.on(id='Recess',side='W+',offset_mm=[0,0])
    def test_stepped_support(self):
        from test_placement import FaceTest
        t=FaceTest();t.setUp()
        t.add(id='Turned',shape='round',parent='A',connect='face',side='W+',profile=[[24,6],[4,8]])
        with self.assertRaisesRegex(ValueError,'sampled support'):t.on(parent='Turned',size=[10,10,10],offset_mm=[0,0])
