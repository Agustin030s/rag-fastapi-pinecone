"""Tests de las métricas (sin API keys ni dependencias): python -m unittest"""

import unittest

from src.metrics import mrr, precision_at_k, precision_from_flags, recall_at_k, recall_at_k_clasico

RECUPERADOS = ["a.md", "b.md", "a.md", "c.md", "d.md"]


class TestRecall(unittest.TestCase):
    def test_hit_si_aparece_un_relevante(self):
        self.assertEqual(recall_at_k(RECUPERADOS, ["c.md"], k=5), 1.0)

    def test_cero_si_el_relevante_queda_fuera_del_top_k(self):
        self.assertEqual(recall_at_k(RECUPERADOS, ["d.md"], k=3), 0.0)

    def test_clasico_cuenta_documentos_unicos(self):
        # a.md aparece dos veces pero es UN documento: 2 de 4 relevantes.
        self.assertEqual(recall_at_k_clasico(RECUPERADOS, ["a.md", "c.md", "x.md", "y.md"], k=5), 0.5)

    def test_sin_relevantes(self):
        self.assertEqual(recall_at_k(RECUPERADOS, [], k=5), 0.0)
        self.assertEqual(recall_at_k_clasico(RECUPERADOS, [], k=5), 0.0)

    def test_k_mayor_que_la_lista(self):
        self.assertEqual(recall_at_k(["a.md"], ["a.md"], k=10), 1.0)
        self.assertEqual(recall_at_k_clasico(["a.md"], ["a.md", "b.md"], k=10), 0.5)

    def test_k_invalido(self):
        with self.assertRaises(ValueError):
            recall_at_k(RECUPERADOS, ["a.md"], k=0)


class TestPrecision(unittest.TestCase):
    def test_cuenta_chunks_incluidos_duplicados(self):
        # a.md (x2) + c.md = 3 chunks relevantes de 5.
        self.assertAlmostEqual(precision_at_k(RECUPERADOS, ["a.md", "c.md"], k=5), 0.6)

    def test_sin_relevantes(self):
        self.assertEqual(precision_at_k(RECUPERADOS, [], k=5), 0.0)

    def test_k_mayor_que_la_lista_divide_por_k(self):
        self.assertAlmostEqual(precision_at_k(["a.md", "b.md"], ["a.md"], k=5), 0.2)

    def test_lista_vacia(self):
        self.assertEqual(precision_at_k([], ["a.md"], k=5), 0.0)

    def test_desde_flags_del_juez(self):
        self.assertAlmostEqual(precision_from_flags([True, False, True, True, False], k=5), 0.6)
        self.assertAlmostEqual(precision_from_flags([True], k=5), 0.2)


class TestMRR(unittest.TestCase):
    def test_primera_posicion(self):
        self.assertEqual(mrr(RECUPERADOS, ["a.md"], k=5), 1.0)

    def test_usa_el_primer_relevante(self):
        # c.md está en la posición 4 y d.md en la 5: cuenta el primero.
        self.assertEqual(mrr(RECUPERADOS, ["d.md", "c.md"], k=5), 0.25)

    def test_duplicados_no_cambian_el_rango(self):
        self.assertEqual(mrr(["b.md", "a.md", "a.md"], ["a.md"], k=5), 0.5)

    def test_sin_relevantes_o_fuera_del_top_k(self):
        self.assertEqual(mrr(RECUPERADOS, [], k=5), 0.0)
        self.assertEqual(mrr(RECUPERADOS, ["d.md"], k=4), 0.0)

    def test_k_mayor_que_la_lista(self):
        self.assertEqual(mrr(["x.md", "a.md"], ["a.md"], k=50), 0.5)


if __name__ == "__main__":
    unittest.main()
