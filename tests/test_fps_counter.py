import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fps_counter import FPSCounter 


class TestFPSCounter(unittest.TestCase):

    def test_nilai_awal_nol_sebelum_pembaruan(self):
        counter = FPSCounter()
        self.assertEqual(counter.value(), 0.0)

    def test_pembaruan_tunggal_belum_menghasilkan_nilai(self):
        counter = FPSCounter()
        self.assertEqual(counter.update(), 0.0)

    def test_menghitung_fps_yang_mendekati_laju_sebenarnya(self):
        counter = FPSCounter(window=10)
        counter.update()

        for _ in range(5):
            time.sleep(0.02)        
            counter.update()

        self.assertGreater(counter.value(), 20.0)
        self.assertLess(counter.value(), 100.0)

    def test_jendela_rerata_membatasi_jumlah_sampel(self):
        counter = FPSCounter(window=3)
        for _ in range(10):
            counter.update()
        self.assertLessEqual(len(counter._intervals), 3)

    def test_reset_mengembalikan_ke_kondisi_awal(self):
        counter = FPSCounter()
        counter.update()
        time.sleep(0.01)
        counter.update()
        self.assertGreater(counter.value(), 0.0)

        counter.reset()
        self.assertEqual(counter.value(), 0.0)

    def test_jendela_tidak_valid_ditolak(self):
        with self.assertRaises(ValueError):
            FPSCounter(window=0)


if __name__ == "__main__":
    unittest.main()
