"""Comprobaciones de protocolo con entradas pequeñas en memoria, sin datasets."""

import hashlib
import importlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pandas as pd
import torch
from flwr.server.strategy.aggregate import aggregate

from movifed.federated.modelos import (
    RegresionLogistica,
    YamnetHead,
    cargar_parametros,
    obtener_parametros,
)
from movifed.fusion.fusion_tardia import ajustar_pesos, fusionar
from movifed.fusion.umbral_oficial import CANDIDATOS, decidir, umbral_optimo_ba
from movifed.modalities.physiological.features import eda_window_features, ppg_window_features
from movifed.modalities.physiological.normalization import normalizar
from movifed.modalities.video.esqueletos import (
    PoseTCN,
    caracteristicas_ventana,
    espejar,
    num_caracteristicas,
)
from movifed.simulation.particiones_federadas import dirichlet_por_etiqueta
from movifed.federated.datos_hogares import _clave
from movifed.utils.rutas_compatibilidad import identidad_ruta, ruta_actual
from scripts.check_repository import notebook_errors


class FusionTests(unittest.TestCase):
    def test_single_available_modality_keeps_probability(self):
        for method in ("media", "logit", "pesos"):
            actual = fusionar([[0.8, np.nan, np.nan]], [[1, 0, 0]], method, [0.2, 0.5, 0.3])
            np.testing.assert_allclose(actual, [0.8])

    def test_weights_are_renormalized(self):
        actual = fusionar([[0.8, 0.2, 0.9]], [[1, 1, 0]], "media", [1, 3, 10])
        np.testing.assert_allclose(actual, [0.35])

    def test_no_available_modalities_is_nan(self):
        self.assertTrue(np.isnan(fusionar([[0.2, 0.3, 0.7]], [[0, 0, 0]])[0]))

    def test_auc_weights_discard_reversed_classifier(self):
        probabilities = np.array([[0.1, 0.9], [0.2, 0.8], [0.8, 0.2], [0.9, 0.1]])
        actual = ajustar_pesos(probabilities, [0, 0, 1, 1])
        np.testing.assert_allclose(actual, [1, 0])

    def test_threshold_tie_uses_lowest_candidate(self):
        self.assertEqual(umbral_optimo_ba([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], [0.3, 0.4]), 0.3)
        np.testing.assert_array_equal(decidir([0.5, 0.50001], 0.5), [0, 1])
        self.assertEqual(len(CANDIDATOS), 181)

    def test_threshold_requires_two_classes(self):
        with self.assertRaises(ValueError):
            umbral_optimo_ba([0.1, 0.2], [0, 0])


class SignalTests(unittest.TestCase):
    def test_absence_of_scr_keeps_missing_latency(self):
        window = pd.DataFrame({"Time_Sec": [0.0, 1.0, 2.0], "EDA_Tonic": [1.0, 2.0, 3.0]})
        result = eda_window_features(window, 0, 3, np.array([]), np.array([]))
        self.assertEqual(result["eda_n_scr"], 0)
        self.assertTrue(np.isnan(result["eda_scr_latency"]))
        self.assertAlmostEqual(result["eda_scl_slope"], 1.0)

    def test_ppg_units_and_window_boundary(self):
        result = ppg_window_features(0, 4, np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(result["ppg_hr_mean"], 60.0)
        self.assertEqual(result["ppg_rmssd"], 0.0)

    def test_test_baseline_uses_first_three_events(self):
        table = pd.DataFrame(
            {
                "actor_id": [1] * 4 + [2] * 4,
                "emotion_code": [0] * 4 + [1] * 4,
                "start_sec_signal": list(range(4)) * 2,
                "x": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
                "y_A": [0] * 8,
            }
        )
        normalized, baseline, _ = normalizar(table, ["x"], {2})
        np.testing.assert_array_equal(baseline, [False] * 4 + [True, True, True, False])
        np.testing.assert_allclose(normalized.loc[4:7, "x"], [-1.0, 0.0, 1.0, 2.0])
        self.assertAlmostEqual(normalized.loc[:3, "x"].std(), 1.0)


class ModelAndPartitionTests(unittest.TestCase):
    def test_historical_cache_identity_is_preserved(self):
        current = "01_Datos/video/rlvs/example.mp4"
        historical = "3.1 Validación Externa (RLVS)/example.mp4"
        self.assertEqual(identidad_ruta(current), historical)
        self.assertEqual(ruta_actual(historical), current)
        self.assertEqual(_clave(current, 0), hashlib.md5(f"{historical}|0".encode()).hexdigest())

    def test_empty_pose_has_expected_shape(self):
        features = caracteristicas_ventana(
            np.zeros((45, 4, 17, 3), np.float32), np.zeros((45, 4, 5), np.float32)
        )
        self.assertEqual(features.shape, (45, 179))
        self.assertEqual(num_caracteristicas(), 179)
        self.assertFalse(features.any())

    def test_horizontal_flip_is_an_involution(self):
        features = torch.arange(2 * 45 * 179, dtype=torch.float32).reshape(2, 45, 179)
        self.assertTrue(torch.equal(espejar(espejar(features)), features))

    def test_final_classifiers_accept_documented_shapes(self):
        with torch.no_grad():
            self.assertEqual(tuple(YamnetHead().eval()(torch.zeros(2, 1024)).shape), (2, 1))
            self.assertEqual(tuple(PoseTCN().eval()(torch.zeros(2, 45, 179)).shape), (2, 1))
            self.assertEqual(
                tuple(RegresionLogistica(np.zeros(7), np.ones(7))(torch.zeros(2, 7)).shape), (2, 1)
            )

    def test_parameter_round_trip_preserves_buffers(self):
        source = RegresionLogistica(np.arange(7), np.ones(7))
        target = RegresionLogistica(np.zeros(7), np.ones(7))
        cargar_parametros(target, obtener_parametros(source))
        for a, b in zip(source.state_dict().values(), target.state_dict().values()):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(len(list(source.parameters())), 2)
        self.assertEqual(len(source.state_dict()), 4)

    def test_fedavg_is_weighted_by_examples(self):
        result = aggregate([([np.array([1.0, 3.0])], 1), ([np.array([5.0, 7.0])], 3)])
        np.testing.assert_allclose(result[0], [4.0, 6.0])

    def test_dirichlet_keeps_every_source_file_and_seed(self):
        pool = pd.DataFrame(
            {
                "archivo": [f"file_{i}" for i in range(40)],
                "label": [0, 1] * 20,
                "n_ventanas": [3] * 40,
            }
        )
        a, ok, _ = dirichlet_por_etiqueta(pool, 3, 1.0, np.random.default_rng(20260926))
        b, _, _ = dirichlet_por_etiqueta(pool, 3, 1.0, np.random.default_rng(20260926))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(a), len(pool))
        self.assertEqual(set(a), {0, 1, 2})
        self.assertTrue(ok)


class TransportTests(unittest.TestCase):
    def test_payload_uses_the_client_and_context_of_each_scenario(self):
        tcp = importlib.import_module("experiments.transport.medir_transporte")
        for scenario in ("plain", "physiological", "secure"):
            with self.subTest(scenario=scenario):
                contexts = []

                def client_fn(context):
                    contexts.append(context.run_config)
                    parameters = SimpleNamespace(tensors=[b"abc", b"12345"])
                    return SimpleNamespace(
                        get_parameters=lambda _: SimpleNamespace(parameters=parameters)
                    )

                with (
                    patch.object(tcp, "ESCENARIO", scenario),
                    patch.object(
                        tcp.importlib,
                        "import_module",
                        return_value=SimpleNamespace(client_fn=client_fn),
                    ) as loader,
                ):
                    actual = tcp._bytes_teoricos_pesos(5, 3, "audio")
                self.assertEqual(actual, (8, 8 * (1 + 2 * 3 * 5)))
                self.assertEqual(contexts, [{"modalidad": "audio"} if scenario == "secure" else {}])
                loader.assert_called_once_with(f"experiments.transport.{scenario}.cliente")

    def test_counter_uses_last_sample(self):
        tcp = importlib.import_module("experiments.transport.medir_transporte")
        samples = [[1, 10, 20], [2, 15, 23], [3, 19, 25]]
        self.assertEqual(tcp._acumulado_en(samples, 1.5), (10, 20))
        self.assertEqual(tcp._acumulado_en(samples, 5), (19, 25))
        self.assertEqual(tcp._acumulado_en(samples, 0), (10, 20))

    def test_saved_schema_keeps_scenario_difference(self):
        tcp = importlib.import_module("experiments.transport.medir_transporte")
        args = SimpleNamespace(
            etiqueta="test",
            escuchar="local",
            destino="local",
            rondas=5,
            clientes=3,
            modalidad="fisio",
        )
        count = SimpleNamespace(
            t0=0,
            conexiones=1,
            hogar_a_servidor=15,
            servidor_a_hogar=25,
            serie=[[1, 0, 0], [2, 8, 12], [3, 15, 25]],
        )
        for scenario in ("plain", "physiological", "secure"):
            with self.subTest(scenario=scenario):
                output, marks, stop = Mock(), Mock(), Mock()
                marks.exists.return_value = True
                marks.read_text.return_value = '{"inicio":1,"fin":3}'
                with (
                    patch.object(tcp, "ESCENARIO", scenario),
                    patch.object(tcp, "_rutas", return_value=(output, marks, stop)),
                    patch.object(tcp, "_bytes_teoricos_pesos", return_value=(8, 248)),
                    patch.object(tcp.time, "time", return_value=3),
                    patch("builtins.print"),
                ):
                    tcp._guardar(args, count, final=True)
                result = json.loads(output.write_text.call_args.args[0])
                self.assertEqual(result["corrida"]["bytes_total"], 40)
                self.assertEqual(result["corrida"]["segundos"], 2)
                self.assertEqual("modalidad" in result["teorico"], scenario == "secure")


class TransportStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_forwarding_counts_only_the_selected_direction(self):
        tcp = importlib.import_module("experiments.transport.medir_transporte")
        reader = SimpleNamespace(read=AsyncMock(side_effect=[b"abc", b"defg", b""]))
        writer = Mock()
        writer.drain = AsyncMock()
        count = SimpleNamespace(hogar_a_servidor=0, servidor_a_hogar=0)
        await tcp._bombear(reader, writer, count, "hogar_a_servidor")
        self.assertEqual((count.hogar_a_servidor, count.servidor_a_hogar), (7, 0))
        self.assertEqual(writer.write.call_count, 2)
        writer.close.assert_called_once()


class PublicationTests(unittest.TestCase):
    def test_clean_notebook_metadata(self):
        notebook = {
            "metadata": {"language_info": {"name": "python"}},
            "cells": [
                {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None}
            ],
        }
        self.assertEqual(notebook_errors(notebook), [])

    def test_notebook_rejects_outputs_and_environment_metadata(self):
        notebook = {
            "metadata": {"interpreter": {"id": "local"}},
            "cells": [
                {
                    "cell_type": "code",
                    "metadata": {},
                    "outputs": [{"text": "x"}],
                    "execution_count": 1,
                }
            ],
        }
        self.assertEqual(len(notebook_errors(notebook)), 2)


if __name__ == "__main__":
    unittest.main()
