import unittest

import numpy as np

from voronoi import dijkstra_on_edges


class TestDijkstraOnEdges(unittest.TestCase):
    def test_aceita_pontos_em_formato_coluna(self):
        edges = [
            (np.array([[0.0], [0.0]]), np.array([[1.0], [0.0]])),
            (np.array([[1.0], [0.0]]), np.array([[2.0], [0.0]])),
        ]

        path = dijkstra_on_edges(edges, (0.0, 0.0), (2.0, 0.0))

        self.assertEqual(path, [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])

    def test_rejeita_ponto_com_numero_errado_de_coordenadas(self):
        with self.assertRaisesRegex(ValueError, "exatamente duas coordenadas"):
            dijkstra_on_edges([((0.0, 0.0), (1.0, 1.0, 1.0))], (0.0, 0.0), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
