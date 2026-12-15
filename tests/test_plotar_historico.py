import unittest

import numpy as np

from plotar_historico import _trajetoria_xy


class TestTrajetoriaXY(unittest.TestCase):
    def test_interrompe_linha_em_saltos_invalidos(self):
        x, y = _trajetoria_xy([
            {"x_m": 0.1, "y_m": 0.2},
            {"x_m": 0.2, "y_m": 0.2},
            {"x_m": 5446.0, "y_m": 0.2},
            {"x_m": 0.3, "y_m": 0.2},
        ])

        self.assertEqual(x[0:2], [0.1, 0.2])
        self.assertTrue(np.isnan(x[2]))
        self.assertEqual(x[3], 0.3)
        self.assertTrue(np.isnan(y[2]))


if __name__ == "__main__":
    unittest.main()
