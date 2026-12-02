"""Mide carga TCP entre SuperNodes y SuperLink con un proxy local.

Conserva el muestreo de bytes en ambos sentidos y las marcas de inicio/fin. --escenario
selecciona el cliente y las salidas; no cambia el protocolo de red.
"""

import argparse
import importlib
import asyncio
import json
import time

from movifed.paths import ROOT

ESCENARIO = "secure"
AQUI = ROOT / "experiments/transport" / ESCENARIO
SALIDA = AQUI / "salida"


def _rutas(etiqueta):
    return (
        SALIDA / f"medicion_red_{etiqueta}.json",
        SALIDA / f"marcas_{etiqueta}.json",
        SALIDA / f".detener_{etiqueta}",
    )


class Contador:
    def __init__(self):
        self.hogar_a_servidor = 0
        self.servidor_a_hogar = 0
        self.conexiones = 0
        self.t0 = time.time()
        self.serie = []  # [t_unix, acumulado hogar->servidor, acumulado servidor->hogar]


async def _bombear(lector, escritor, cont, sentido):
    try:
        while True:
            datos = await lector.read(65536)
            if not datos:
                break
            setattr(cont, sentido, getattr(cont, sentido) + len(datos))
            escritor.write(datos)
            await escritor.drain()
    except (ConnectionError, OSError, asyncio.CancelledError):
        pass
    finally:
        try:
            escritor.close()
        except Exception:
            pass


async def proxy(a):
    salida, marcas, detener = _rutas(a.etiqueta)
    SALIDA.mkdir(parents=True, exist_ok=True)
    detener.unlink(missing_ok=True)
    cont = Contador()
    host_d, port_d = a.destino.rsplit(":", 1)
    host_e, port_e = a.escuchar.rsplit(":", 1)

    async def manejar(cli_lector, cli_escritor):
        try:
            srv_lector, srv_escritor = await asyncio.open_connection(host_d, int(port_d))
        except OSError:
            cli_escritor.close()
            return
        cont.conexiones += 1
        await asyncio.gather(
            _bombear(cli_lector, srv_escritor, cont, "hogar_a_servidor"),
            _bombear(srv_lector, cli_escritor, cont, "servidor_a_hogar"),
        )

    servidor = await asyncio.start_server(manejar, host_e, int(port_e))
    print(
        f"Proxy escuchando en {a.escuchar} -> {a.destino}. Para cerrar: --detener, Ctrl+C o "
        f"{a.segundos or 'sin'} s de tope.",
        flush=True,
    )
    try:
        while True:
            await asyncio.sleep(0.5)
            cont.serie.append([round(time.time(), 3), cont.hogar_a_servidor, cont.servidor_a_hogar])
            if len(cont.serie) % 4 == 0:
                _guardar(a, cont, final=False)
            if detener.exists() or (a.segundos and time.time() - cont.t0 >= a.segundos):
                break
    finally:
        servidor.close()
        cont.serie.append([round(time.time(), 3), cont.hogar_a_servidor, cont.servidor_a_hogar])
        _guardar(a, cont, final=True)
        detener.unlink(missing_ok=True)


def _acumulado_en(serie, t):
    """Bytes acumulados (ambos sentidos) en el instante t: última muestra <= t."""
    previas = [s for s in serie if s[0] <= t]
    s = previas[-1] if previas else serie[0]
    return s[1], s[2]


def _bytes_teoricos_pesos(rondas, clientes, modalidad="fisio"):
    """Bytes de parámetros: un envío inicial más ida y vuelta por ronda y cliente.
    Usa el cliente y el modelo del escenario seleccionado."""
    from flwr.common import Context, GetParametersIns, RecordDict

    cliente = importlib.import_module(f"experiments.transport.{ESCENARIO}.cliente")

    ctx = Context(
        run_id=0,
        node_id=0,
        node_config={"partition-id": 0, "num-partitions": clientes},
        state=RecordDict(),
        run_config={"modalidad": modalidad} if ESCENARIO == "secure" else {},
    )
    params = cliente.client_fn(ctx).get_parameters(GetParametersIns(config={})).parameters
    por_mensaje = sum(len(t) for t in params.tensors)
    return por_mensaje, por_mensaje * (1 + 2 * clientes * rondas)


def _guardar(a, cont, final):
    salida, marcas, _ = _rutas(a.etiqueta)
    r = {
        "etiqueta": a.etiqueta,
        "metodo": "proxy TCP en 127.0.0.1 entre SuperNodes y el Fleet API del SuperLink",
        "escuchar": a.escuchar,
        "destino": a.destino,
        "final": final,
        "segundos_medidos": round(time.time() - cont.t0, 2),
        "conexiones_tcp": cont.conexiones,
        "bytes_hogar_a_servidor_total": cont.hogar_a_servidor,
        "bytes_servidor_a_hogar_total": cont.servidor_a_hogar,
        "bytes_total": cont.hogar_a_servidor + cont.servidor_a_hogar,
    }
    if final and marcas.exists() and cont.serie:
        m = json.loads(marcas.read_text(encoding="utf-8"))
        if "inicio" in m and "fin" in m:
            ti, tf = m["inicio"], m["fin"]
            hi, si = _acumulado_en(cont.serie, ti)
            hf, sf = _acumulado_en(cont.serie, tf)
            # Reposo: tasa entre la primera muestra con tráfico y la marca de inicio
            con_trafico = [s for s in cont.serie if s[1] + s[2] > 0 and s[0] <= ti]
            tasa_reposo = 0.0
            if len(con_trafico) >= 2 and ti - con_trafico[0][0] > 1:
                b0 = con_trafico[0][1] + con_trafico[0][2]
                tasa_reposo = ((hi + si) - b0) / (ti - con_trafico[0][0])
            corrida = (hf - hi) + (sf - si)
            sin_reposo = corrida - tasa_reposo * (tf - ti)
            r["corrida"] = {
                "segundos": round(tf - ti, 2),
                "bytes_hogar_a_servidor": hf - hi,
                "bytes_servidor_a_hogar": sf - si,
                "bytes_total": corrida,
                "bytes_por_segundo_en_reposo": round(tasa_reposo, 1),
                "bytes_total_descontando_reposo": round(sin_reposo),
            }
            try:
                por_mensaje, teorico = _bytes_teoricos_pesos(a.rondas, a.clientes, a.modalidad)
                r["teorico"] = {
                    "rondas": a.rondas,
                    "clientes": a.clientes,
                    "bytes_pesos_por_mensaje": por_mensaje,
                    "bytes_pesos_minimos_corrida": teorico,
                    "nota": "1 get_parameters inicial + por ronda y cliente: pesos de ida (FitIns) y de vuelta (FitRes)",
                }
                if ESCENARIO == "secure":
                    r["teorico"] = {"modalidad": a.modalidad, **r["teorico"]}
                r["overhead_sobre_teorico_pct"] = round(100 * (sin_reposo - teorico) / teorico, 1)
            except Exception as e:  # Conserva la medición si falla la estimación teórica.
                r["teorico_error"] = repr(e)
    salida.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    if final:
        print(json.dumps(r, indent=2, ensure_ascii=False), flush=True)
        print(f"\nGuardado: {salida}", flush=True)


def main():
    global ESCENARIO, SALIDA
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--escenario",
        choices=["plain", "physiological", "secure"],
        default="secure",
        help="aplicación Flower y directorio de resultados de la prueba",
    )
    p.add_argument("--etiqueta", default="fisio_K3_R5", help="para nombrar los archivos de salida")
    p.add_argument("--escuchar", default="127.0.0.1:9192", help="donde se conectan los SuperNodes")
    p.add_argument("--destino", default="127.0.0.1:9092", help="Fleet API del SuperLink")
    p.add_argument("--segundos", type=float, default=0, help="tope de tiempo (0 = sin tope)")
    p.add_argument(
        "--rondas", type=int, default=5, help="para el tamaño teórico (num-server-rounds)"
    )
    p.add_argument(
        "--clientes", type=int, default=3, help="para el tamaño teórico (num-partitions)"
    )
    p.add_argument(
        "--modalidad",
        default="fisio",
        choices=["fisio", "audio", "video"],
        help="para el tamaño teórico",
    )
    p.add_argument(
        "--marcar", choices=["inicio", "fin"], help="solo guarda una marca de tiempo y sale"
    )
    p.add_argument(
        "--detener", action="store_true", help="pide al proxy en curso que guarde y cierre"
    )
    a = p.parse_args()
    if a.escenario != "secure" and a.modalidad != "fisio":
        p.error("Las pruebas plain y physiological solo utilizan la modalidad fisio.")
    ESCENARIO = a.escenario
    SALIDA = ROOT / "experiments/transport" / ESCENARIO / "salida"
    salida, marcas, detener = _rutas(a.etiqueta)
    SALIDA.mkdir(parents=True, exist_ok=True)

    if a.marcar:
        m = json.loads(marcas.read_text(encoding="utf-8")) if marcas.exists() else {}
        m[a.marcar] = time.time()
        marcas.write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"marca '{a.marcar}' guardada en {marcas}")
        return
    if a.detener:
        detener.touch()
        print(f"pedido de cierre enviado ({detener})")
        return
    try:
        asyncio.run(proxy(a))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
