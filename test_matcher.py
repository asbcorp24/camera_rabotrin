import unittest
import numpy as np
from matcher import compare

class TestMatcher(unittest.TestCase):
    def test_identical(self):
        a = np.array([[0,0],[.5,.5],[1,1]])
        self.assertAlmostEqual(compare(a,a),0)

    def test_repeated_samples(self):
        a = np.array([[0,0],[.5,.5],[1,1]])
        self.assertAlmostEqual(compare(a,np.repeat(a,3,axis=0)),0)

    def test_offset(self):
        a = np.zeros((10,4))
        self.assertAlmostEqual(compare(a,a+.2),.2)

    def test_missing(self):
        a = np.zeros((10,4))
        a[0,0]=np.nan
        with self.assertRaises(ValueError):
            compare(a,a)

if __name__ == "__main__":
    unittest.main()
