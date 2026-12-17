import threading
import unittest

from RF_posicao_rv import _RobotClient


class TestRobotClientTelemetria(unittest.TestCase):
    def setUp(self):
        self.client = _RobotClient.__new__(_RobotClient)
        self.client._lock = threading.Lock()
        self.client.pose = {"x": 0.5, "y": 0.5, "th": 0.0}
        self.client._pose_reset_pending = False
        self.client._pose_reset_target = None
        self.client.telemetry = {"v": 0.0, "w": 0.0}
        self.client.odom_count = 1
        self.client.odom_rejects = 0

    def test_rejeita_salto_de_odometria_impossivel(self):
        self.client._handle_line("<O,5446.0,0.5,0,0,0>")

        self.assertEqual(self.client.pose["x"], 0.5)
        self.assertEqual(self.client.odom_rejects, 1)

    def test_aceita_mudanca_de_pose_solicitada(self):
        self.client._pose_reset_pending = True
        self.client._pose_reset_target = (1.5, 0.5)

        self.client._handle_line("<O,1.5,0.5,0,0,0>")

        self.assertEqual(self.client.pose["x"], 1.5)
        self.assertFalse(self.client._pose_reset_pending)

    def test_nao_aceita_amostra_corrompida_durante_reset(self):
        self.client._pose_reset_pending = True
        self.client._pose_reset_target = (1.5, 0.5)

        self.client._handle_line("<O,5446.0,0.5,0,0,0>")

        self.assertEqual(self.client.pose["x"], 0.5)
        self.assertTrue(self.client._pose_reset_pending)


if __name__ == "__main__":
    unittest.main()
