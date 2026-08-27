"""
Pengujian unit modul src/utils.py.

Referensi PRD Bab 10.1 — Pengujian Unit atas fungsi individual modul utils.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import ( 
    clamp,
    get_class_color,
    timestamped_name,
    unique_path,
)


class TestGetClassColor(unittest.TestCase):

    def test_warna_konsisten_untuk_kelas_yang_sama(self):
        self.assertEqual(get_class_color(0), get_class_color(0))
        self.assertEqual(get_class_color(39), get_class_color(39))

    def test_warna_berbeda_antar_kelas(self):
        colors = {get_class_color(class_id) for class_id in range(80)}
        self.assertGreaterEqual(len(colors), 78)

    def test_komponen_warna_berada_pada_rentang_valid(self):
        for class_id in range(80):
            for channel in get_class_color(class_id):
                self.assertGreaterEqual(channel, 0)
                self.assertLessEqual(channel, 255)

    def test_mengembalikan_tuple_bgr_tiga_komponen(self):
        color = get_class_color(7)
        self.assertIsInstance(color, tuple)
        self.assertEqual(len(color), 3)


class TestTimestampedName(unittest.TestCase):

    def test_format_nama_berkas(self):
        name = timestamped_name(prefix="rtod", extension=".jpg")
        self.assertRegex(name, r"^rtod_\d{8}_\d{6}_\d{3}\.jpg$")

    def test_menghormati_prefix_dan_ekstensi_kustom(self):
        name = timestamped_name(prefix="demo", extension=".png")
        self.assertTrue(name.startswith("demo_"))
        self.assertTrue(name.endswith(".png"))


class TestUniquePath(unittest.TestCase):

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.directory = Path(self._temp.name)
        self.addCleanup(self._temp.cleanup)

    def test_nama_belum_terpakai_dikembalikan_apa_adanya(self):
        path = unique_path(self.directory, "rtod_20260729_142530_812.jpg")
        self.assertEqual(path.name, "rtod_20260729_142530_812.jpg")

    def test_nama_bertabrakan_memperoleh_sufiks_pencacah(self):
        (self.directory / "rtod.jpg").touch()

        path = unique_path(self.directory, "rtod.jpg")
        self.assertEqual(path.name, "rtod_1.jpg")

    def test_tabrakan_berulang_menaikkan_pencacah(self):
        for name in ("rtod.jpg", "rtod_1.jpg", "rtod_2.jpg"):
            (self.directory / name).touch()

        path = unique_path(self.directory, "rtod.jpg")
        self.assertEqual(path.name, "rtod_3.jpg")

    def test_jalur_yang_dikembalikan_selalu_belum_ada(self):
        created = []
        for _ in range(50):
            path = unique_path(self.directory, "rtod_20260729_142530_812.jpg")
            self.assertFalse(path.exists())
            path.touch()
            created.append(path)

        self.assertEqual(len({p.name for p in created}), 50)

    def test_ekstensi_dipertahankan(self):
        (self.directory / "rtod.png").touch()

        path = unique_path(self.directory, "rtod.png")
        self.assertEqual(path.suffix, ".png")


class TestClamp(unittest.TestCase):

    def test_nilai_di_dalam_rentang_tidak_berubah(self):
        self.assertEqual(clamp(0.5, 0.1, 0.95), 0.5)

    def test_nilai_di_bawah_batas_bawah_dipotong(self):
        self.assertEqual(clamp(-3.0, 0.1, 0.95), 0.1)

    def test_nilai_di_atas_batas_atas_dipotong(self):
        self.assertEqual(clamp(1.4, 0.1, 0.95), 0.95)

    def test_nilai_tepat_pada_batas(self):
        self.assertEqual(clamp(0.1, 0.1, 0.95), 0.1)
        self.assertEqual(clamp(0.95, 0.1, 0.95), 0.95)


if __name__ == "__main__":
    unittest.main()
