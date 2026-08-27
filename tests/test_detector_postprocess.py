import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detector import Detection, Detector  

FRAME_SHAPE = (480, 640)      
CLASS_NAMES = {0: "person", 39: "bottle", 67: "cell phone"}


def postprocess(raw_boxes, confidence_threshold=0.5, max_detections=50):
    return Detector.postprocess(
        raw_boxes,
        frame_shape=FRAME_SHAPE,
        confidence_threshold=confidence_threshold,
        class_names=CLASS_NAMES,
        max_detections=max_detections,
    )


class TestPenyaringanAmbangKeyakinan(unittest.TestCase):

    def test_prediksi_di_bawah_ambang_dibuang(self):
        raw = [
            (10, 10, 100, 100, 0.91, 0),
            (120, 40, 200, 180, 0.32, 39),
        ]
        detections = postprocess(raw, confidence_threshold=0.5)

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].class_name, "person")

    def test_menaikkan_ambang_mengurangi_jumlah_deteksi(self):
        raw = [
            (10, 10, 100, 100, 0.95, 0),
            (120, 40, 200, 180, 0.72, 39),
            (300, 90, 380, 200, 0.55, 67),
        ]
        self.assertEqual(len(postprocess(raw, confidence_threshold=0.50)), 3)
        self.assertEqual(len(postprocess(raw, confidence_threshold=0.90)), 1)

    def test_prediksi_tepat_pada_ambang_dipertahankan(self):
        raw = [(10, 10, 100, 100, 0.50, 0)]
        self.assertEqual(len(postprocess(raw, confidence_threshold=0.50)), 1)

    def test_tanpa_prediksi_menghasilkan_daftar_kosong(self):
        self.assertEqual(postprocess([]), [])


class TestPembatasanKoordinat(unittest.TestCase):

    def test_koordinat_negatif_dipotong_ke_nol(self):
        raw = [(-40, -25, 100, 120, 0.88, 0)]
        x1, y1, _, _ = postprocess(raw)[0].bbox

        self.assertEqual(x1, 0)
        self.assertEqual(y1, 0)

    def test_koordinat_melampaui_bingkai_dipotong(self):
        raw = [(500, 400, 900, 700, 0.88, 0)]
        _, _, x2, y2 = postprocess(raw)[0].bbox

        self.assertEqual(x2, FRAME_SHAPE[1] - 1)
        self.assertEqual(y2, FRAME_SHAPE[0] - 1)

    def test_kotak_berdimensi_nol_dibuang(self):
        raw = [(50, 50, 50, 50, 0.99, 0)]
        self.assertEqual(postprocess(raw), [])

    def test_koordinat_terbalik_dibuang(self):
        raw = [(200, 200, 100, 100, 0.99, 0)]
        self.assertEqual(postprocess(raw), [])


class TestStrukturDanUrutanHasil(unittest.TestCase):

    def test_hasil_diurutkan_menurun_berdasarkan_keyakinan(self):
        raw = [
            (10, 10, 100, 100, 0.61, 0),
            (120, 40, 200, 180, 0.94, 39),
            (300, 90, 380, 200, 0.77, 67),
        ]
        scores = [detection.confidence for detection in postprocess(raw)]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_batas_maksimum_deteksi_dihormati(self):
        raw = [(i, i, i + 30, i + 30, 0.9, 0) for i in range(0, 200, 10)]
        detections = postprocess(raw, max_detections=5)
        self.assertEqual(len(detections), 5)

    def test_deteksi_simultan_banyak_objek(self):
        raw = [
            (10, 10, 100, 100, 0.94, 0),
            (120, 40, 200, 180, 0.87, 39),
            (300, 90, 380, 200, 0.71, 67),
        ]
        names = {detection.class_name for detection in postprocess(raw)}
        self.assertEqual(names, {"person", "bottle", "cell phone"})

    def test_bentuk_kamus_sesuai_kontrak_bab_9_3(self):
        detection = postprocess([(10, 10, 100, 100, 0.94, 0)])[0]
        payload = detection.as_dict()

        self.assertEqual(
            set(payload), {"class_id", "class_name", "confidence", "bbox"}
        )
        self.assertIsInstance(payload["class_id"], int)
        self.assertIsInstance(payload["class_name"], str)
        self.assertIsInstance(payload["confidence"], float)
        self.assertEqual(len(payload["bbox"]), 4)

    def test_kelas_tak_dikenal_diberi_nama_cadangan(self):
        detection = postprocess([(10, 10, 100, 100, 0.94, 77)])[0]
        self.assertEqual(detection.class_name, "class_77")

    def test_detection_bersifat_imutabel(self):
        detection = Detection(0, "person", 0.9, (0, 0, 10, 10))
        with self.assertRaises(Exception):
            detection.confidence = 0.1


if __name__ == "__main__":
    unittest.main()
