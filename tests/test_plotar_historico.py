import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plotar_historico import (
    _extrair_orientacoes,
    _remover_prefixo_antes_do_inicio,
    _trajetoria_xy,
    calcular_distancia_percorrida,
)


class TestTrajetoriaXY(unittest.TestCase):
    def test_extrai_orientacoes_em_radianos_e_graus(self):
        xs, ys, thetas = _extrair_orientacoes([
            {"x_m": 0.0, "y_m": 0.0, "theta_rad": np.pi / 2},
            {"x_m": 0.1, "y_m": 0.0, "theta_deg": 180},
        ])

        self.assertEqual(xs, [0.0, 0.1])
        self.assertEqual(ys, [0.0, 0.0])
        np.testing.assert_allclose(thetas, [np.pi / 2, np.pi])

    def test_calcula_distancia_acumulada_da_odometria(self):
        historico = {
            "inicio": {"x_m": 0.0, "y_m": 0.0},
            "amostras": [
                {"odometria": {"x_m": 1.0, "y_m": 1.0}},
                {"odometria": {"x_m": 0.03, "y_m": 0.04}},
                {"odometria": {"x_m": 0.06, "y_m": 0.08}},
                {"odometria": {"x_m": 5.0, "y_m": 5.0}},
                {"odometria": {"x_m": 0.09, "y_m": 0.12}},
                {"odometria": {"x_m": 0.12, "y_m": 0.16}},
            ],
        }
        with TemporaryDirectory() as diretorio:
            caminho = Path(diretorio) / "historico.json"
            caminho.write_text(json.dumps(historico), encoding="utf-8")

            distancia = calcular_distancia_percorrida(caminho)

        self.assertAlmostEqual(distancia, 0.15)

    def test_descarta_odometria_anterior_ao_inicio_da_missao(self):
        pontos = [
            {"x_m": 1.2636, "y_m": -0.1447},
            {"x_m": 1.2636, "y_m": -0.1447},
            {"x_m": 0.1172, "y_m": 0.1414},
            {"x_m": 0.13, "y_m": 0.15},
        ]

        resultado = _remover_prefixo_antes_do_inicio(
            pontos, {"x_m": 0.11719, "y_m": 0.14141}
        )

        self.assertEqual(resultado, pontos[2:])

    def test_interrompe_linha_em_saltos_invalidos(self):
        x, y = _trajetoria_xy([
            {"x_m": 0.1, "y_m": 0.2},
            {"x_m": 0.2, "y_m": 0.2},
            {"x_m": 5446.0, "y_m": 0.2},
            {"x_m": 0.3, "y_m": 0.2},
        ])

        self.assertEqual(x[0:2], [0.1, 0.2])
        self.assertTrue(np.isnan(x[2]))
        self.assertTrue(np.isnan(y[2]))
        self.assertEqual(x[3], 0.3)


if __name__ == "__main__":
    unittest.main()
