import unittest
import numpy as np
import pywt
from experiments import ecg_tfg_main as e
from experiments import fourier_wavelet_apps as a

class SignalTests(unittest.TestCase):
    def test_normalization(self):
        y=e.normalize([2,4,6])
        self.assertAlmostEqual(y.mean(),0)
        self.assertAlmostEqual(y.std(),1)
        np.testing.assert_array_equal(e.normalize([2,2]),[0,0])

    def test_rmse_prd(self):
        x=np.array([1.,2.,3.])
        self.assertEqual(e.rmse(x,x),0)
        self.assertEqual(e.prd(x,x),0)
        self.assertAlmostEqual(a.rmse(x,x+1),1)

    def test_snr(self):
        x=np.ones(100)
        self.assertAlmostEqual(e.compute_snr(x,x+0.1),20,places=7)

    def test_dwt_roundtrip(self):
        x=e.synthetic_ecg()
        np.testing.assert_allclose(pywt.waverec(pywt.wavedec(x,'db4',level=4),'db4')[:len(x)],x,atol=1e-10)

    def test_denoising(self):
        x=e.synthetic_ecg()
        np.random.seed(e.SEED)
        noisy=e.add_white_noise(x,8)
        y=e.wavelet_denoise(noisy)
        self.assertEqual(len(y),len(x))
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(e.rmse(x,y),e.rmse(x,noisy))

    def test_peak_match_unique(self):
        m=e.compare_peaks(np.array([100,110]),np.array([105]),360)
        self.assertEqual((m['matched'],m['false_negatives'],m['false_positives']),(1,1,0))
        self.assertAlmostEqual(m['f1'],2/3)

    def test_peak_detection(self):
        x=e.synthetic_ecg()
        p,_,_=e.detect_r_peaks(x,e.FS)
        self.assertGreater(len(p),45)
        self.assertLess(len(p),55)

    def test_fft_frequency(self):
        fs=2000
        t=np.arange(fs)/fs
        freq=np.fft.rfftfreq(len(t),1/fs)
        self.assertEqual(freq[np.argmax(abs(np.fft.rfft(np.sin(2*np.pi*440*t))))],440)

if __name__ == '__main__':
    unittest.main()
