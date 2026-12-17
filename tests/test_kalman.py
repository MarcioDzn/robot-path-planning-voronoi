import unittest

import numpy as np

from fusao import FusaoPose


class TestFusaoPose(unittest.TestCase):
    def test_iniciar_sem_medida_de_orientacao_corrige_posicao(self):
        fusao = FusaoPose()
        fusao.iniciar(0.0, 0.0, 0.0, None)
        fusao.atualizar_camera(0.01, 0.02, 0.1)

        x, y, theta = fusao.pose(0.0, 0.0)

        self.assertAlmostEqual(x, 0.00917431)
        self.assertAlmostEqual(y, 0.01834862)
        self.assertAlmostEqual(theta, 0.0)
        self.assertEqual(fusao.ekf.H.shape, (2, 3))
        self.assertEqual(fusao.ekf.V.shape, (2, 2))
        self.assertEqual(fusao.ekf.R.shape, (2, 2))

    def test_iniciar_com_medida_de_orientacao_corrige_pose_completa(self):
        fusao = FusaoPose()
        fusao.iniciar(0.0, 0.0, 0.0, np.deg2rad(1))
        fusao.atualizar_camera(0.01, 0.02, 0.1)

        x, y, theta = fusao.pose(0.0, 0.0)

        self.assertAlmostEqual(x, 0.00917431)
        self.assertAlmostEqual(y, 0.01834862)
        self.assertAlmostEqual(theta, 0.09615385)
        self.assertEqual(fusao.ekf.H.shape, (3, 3))
        self.assertEqual(fusao.ekf.V.shape, (3, 3))
        self.assertEqual(fusao.ekf.R.shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
