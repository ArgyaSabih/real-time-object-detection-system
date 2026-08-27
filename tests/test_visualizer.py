import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detector import Detection  
from src.visualizer import Visualizer  

FRAME_HEIGHT, FRAME_WIDTH = 480, 640


def blank_frame() -> np.ndarray:
    return np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)


class TestVisualizerDraw(unittest.TestCase):

    def setUp(self):
        self.visualizer = Visualizer(show_hud=False, show_help=False)

    def test_bingkai_masukan_tidak_dimodifikasi(self):
        frame = blank_frame()
        detections = [Detection(0, "person", 0.94, (50, 60, 200, 400))]

        self.visualizer.draw(frame, detections)
        self.assertEqual(frame.sum(), 0)

    def test_anotasi_mengubah_piksel_bingkai_keluaran(self):
        detections = [Detection(0, "person", 0.94, (50, 60, 200, 400))]
        annotated = self.visualizer.draw(blank_frame(), detections)

        self.assertGreater(annotated.sum(), 0)

    def test_dimensi_keluaran_sama_dengan_masukan(self):
        annotated = self.visualizer.draw(blank_frame(), [])
        self.assertEqual(annotated.shape, (FRAME_HEIGHT, FRAME_WIDTH, 3))

    def test_tanpa_deteksi_tidak_menggambar_apa_pun(self):
        annotated = self.visualizer.draw(blank_frame(), [])
        self.assertEqual(annotated.sum(), 0)

    def test_kotak_pada_tepi_atas_bingkai_tidak_menimbulkan_galat(self):
        detections = [Detection(0, "person", 0.94, (10, 0, 150, 200))]
        annotated = self.visualizer.draw(blank_frame(), detections)
        self.assertGreater(annotated.sum(), 0)

    def test_kotak_pada_tepi_kanan_bingkai_tidak_menimbulkan_galat(self):
        detections = [
            Detection(67, "cell phone", 0.71, (FRAME_WIDTH - 30, 100, FRAME_WIDTH - 1, 300))
        ]
        annotated = self.visualizer.draw(blank_frame(), detections)
        self.assertGreater(annotated.sum(), 0)

    def test_banyak_deteksi_digambar_sekaligus(self):
        detections = [
            Detection(0, "person", 0.94, (20, 40, 180, 400)),
            Detection(39, "bottle", 0.87, (250, 120, 330, 350)),
            Detection(67, "cell phone", 0.71, (400, 200, 520, 320)),
        ]
        annotated = self.visualizer.draw(blank_frame(), detections)
        self.assertGreater(annotated.sum(), 0)


class TestPanelInformasi(unittest.TestCase):

    def test_panel_menggambar_piksel_pada_bingkai_kosong(self):
        visualizer = Visualizer(show_hud=True, show_help=False)
        annotated = visualizer.draw(blank_frame(), [], fps=22.4)
        self.assertGreater(annotated.sum(), 0)

    def test_toggle_mengalihkan_visibilitas_panel(self):
        visualizer = Visualizer(show_hud=True, show_help=False)

        self.assertFalse(visualizer.toggle_hud())
        self.assertFalse(visualizer.show_hud)
        self.assertTrue(visualizer.toggle_hud())
        self.assertTrue(visualizer.show_hud)

    def test_panel_tersembunyi_tidak_menggambar_apa_pun(self):
        visualizer = Visualizer(show_hud=False, show_help=False)
        annotated = visualizer.draw(blank_frame(), [], fps=22.4)
        self.assertEqual(annotated.sum(), 0)

    def test_baris_bantuan_digambar_saat_diaktifkan(self):
        visualizer = Visualizer(show_hud=False, show_help=True)
        annotated = visualizer.draw(blank_frame(), [])
        self.assertGreater(annotated.sum(), 0)


if __name__ == "__main__":
    unittest.main()
