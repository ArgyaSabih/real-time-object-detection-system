import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  


class TestEmbeddedInputSize(unittest.TestCase):

    def test_bobot_pytorch_tidak_mengandung_petunjuk_ukuran(self):
        self.assertIsNone(config._embedded_input_size("yolo26n.pt"))

    def test_artefak_onnx_dikenali(self):
        self.assertEqual(config._embedded_input_size("yolo26n_416.onnx"), 416)
        self.assertEqual(config._embedded_input_size("yolo26n_640.onnx"), 640)

    def test_direktori_openvino_dikenali(self):
        self.assertEqual(
            config._embedded_input_size("yolo26n_320_openvino_model"), 320
        )

    def test_ukuran_di_luar_pilihan_tidak_dikenali(self):
        self.assertIsNone(config._embedded_input_size("yolo26n_512.onnx"))


class TestValidate(unittest.TestCase):

    def test_konfigurasi_baku_lulus(self):
        config.validate()       

    def test_confidence_di_luar_rentang_ditolak(self):
        with mock.patch.object(config, "CONFIDENCE_THRESHOLD", 0.99):
            with self.assertRaises(ValueError) as ctx:
                config.validate()
        self.assertIn("CONFIDENCE_THRESHOLD", str(ctx.exception))

    def test_input_size_tidak_sah_ditolak(self):
        with mock.patch.object(config, "INPUT_SIZE", 512):
            with self.assertRaises(ValueError) as ctx:
                config.validate()
        self.assertIn("INPUT_SIZE", str(ctx.exception))

    def test_device_tidak_sah_ditolak(self):
        with mock.patch.object(config, "DEVICE", "tpu"):
            with self.assertRaises(ValueError) as ctx:
                config.validate()
        self.assertIn("DEVICE", str(ctx.exception))

    def test_bobot_ekspor_tidak_sinkron_dengan_input_size_ditolak(self):
        with mock.patch.object(config, "MODEL_NAME", "yolo26n_640.onnx"), \
             mock.patch.object(config, "INPUT_SIZE", 416):
            with self.assertRaises(ValueError) as ctx:
                config.validate()

        message = str(ctx.exception)
        self.assertIn("yolo26n_640.onnx", message)
        self.assertIn("640", message)
        self.assertIn("416", message)

    def test_bobot_ekspor_sinkron_diterima(self):
        with mock.patch.object(config, "MODEL_NAME", "yolo26n_640.onnx"), \
             mock.patch.object(config, "INPUT_SIZE", 640):
            config.validate()

    def test_bobot_pytorch_bebas_dari_pemeriksaan_sinkronisasi(self):
        with mock.patch.object(config, "MODEL_NAME", "yolo26n.pt"), \
             mock.patch.object(config, "INPUT_SIZE", 320):
            config.validate()

    def test_seluruh_galat_dilaporkan_sekaligus(self):
        with mock.patch.object(config, "INPUT_SIZE", 512), \
             mock.patch.object(config, "DEVICE", "tpu"):
            with self.assertRaises(ValueError) as ctx:
                config.validate()

        message = str(ctx.exception)
        self.assertIn("INPUT_SIZE", message)
        self.assertIn("DEVICE", message)


if __name__ == "__main__":
    unittest.main()
