import unittest
from harness.controlador import decision, skill
from harness.validador import validar_citas

class TestHarness(unittest.TestCase):
    def setUp(self):
        self.f = [{'id': 3, 'pagina': 7, 'texto': 'La resistencia es de 4 ohmios.'}]
    def test_literal(self):
        self.assertEqual(validar_citas('{"citas":[{"id":3,"texto":"La resistencia es de 4 ohmios."}]}', self.f)[0]['pagina'], 7)
    def test_inventada(self):
        self.assertFalse(validar_citas('{"citas":[{"id":3,"texto":"La resistencia es de 8 ohmios."}]}', self.f))
    def test_id_falso(self):
        self.assertFalse(validar_citas('{"citas":[{"id":4,"texto":"La resistencia es de 4 ohmios."}]}', self.f))
    def test_json_invalido(self):
        self.assertFalse(validar_citas('respuesta libre', self.f))
    def test_rechazo(self):
        self.assertFalse(decision(lambda *_: 'INVALIDO', '', pregunta='x'))
    def test_etiqueta_ambigua(self):
        self.assertFalse(decision(lambda *_: 'VALIDO o INVALIDO', '', pregunta='x'))
    def test_aceptacion(self):
        self.assertTrue(decision(lambda *_: 'VALIDO', '', pregunta='x'))
    def test_error(self):
        def fallo(*_): raise RuntimeError()
        self.assertFalse(decision(fallo, '', pregunta='x'))
    def test_skills(self):
        self.assertTrue(skill('circuitos'))
        self.assertTrue(skill('documental'))

if __name__ == '__main__': unittest.main()
