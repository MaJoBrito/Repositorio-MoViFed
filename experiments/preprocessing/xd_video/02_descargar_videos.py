"""Descarga los videos seleccionados de XD-Violence con reanudación y verificación de integridad."""

import os
import shutil
import csv
import random
import threading
import time
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from movifed.paths import DATA_ROOT, CACHE_ROOT

BASE = DATA_ROOT / "video/xd_violence"
OUT = BASE / "videos"
LOG = BASE / "salida" / "descarga.log"
PARCIAL = CACHE_ROOT / "xdviolence" / "descarga_parcial"
INCONSISTENTES = (
    BASE / "salida" / "inconsistentes_servidor.csv"
)  # Split,rel,bytes_api,bytes_servidor
RAW = "https://huggingface.co/datasets/jherng/xd-violence/resolve/main/data/video/"
CHUNK = 1 << 20
SEMILLA, N_NORMALES = 20260926, 1000
HILOS, VEL_MIN, VENTANA_VEL = 4, 50_000, 60  # Bytes/s mínimos medidos cada 60 s
_LOCK = threading.Lock()


class Lenta(Exception):
    pass


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(p):
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bajar(rel, esperado, destino, split, oid):
    final = destino
    if final.exists() and final.stat().st_size == esperado:
        return "ya"
    part = PARCIAL / split / (rel + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    final.parent.mkdir(parents=True, exist_ok=True)
    mayores = 0
    for intento in range(1, 31):
        ya = part.stat().st_size if part.exists() else 0
        if ya > esperado:
            mayores += 1
            if (
                mayores >= 2
            ):  # El servidor entrega otro tamaño que el de la API: no se puede verificar
                log(
                    f"INCONSISTENTE {rel}: el servidor entrega {ya} B y la API declara {esperado} B; se excluye"
                )
                with _LOCK, open(INCONSISTENTES, "a", encoding="utf-8") as f:
                    f.write(f"{split},{rel},{esperado},{ya}\n")
                part.unlink()
                return "inconsistente"
            part.unlink()
            ya = 0
        if ya < esperado:
            try:
                req = urllib.request.Request(
                    RAW + urllib.parse.quote(rel),
                    headers={"Range": f"bytes={ya}-", "User-Agent": "python-urllib"},
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    modo = "ab" if r.status == 206 else "wb"
                    with open(part, modo) as f:
                        t_ref, b_ref = time.time(), 0
                        while True:
                            b = r.read(CHUNK)
                            if not b:
                                break
                            f.write(b)
                            b_ref += len(b)
                            if time.time() - t_ref >= VENTANA_VEL:
                                if b_ref / (time.time() - t_ref) < VEL_MIN:
                                    raise Lenta(f"{b_ref / (time.time() - t_ref) / 1e3:.0f} KB/s")
                                t_ref, b_ref = time.time(), 0
            except Exception as e:
                log(f"REINTENTO {intento} {rel}: {e!r}")
                time.sleep(2 if isinstance(e, Lenta) else min(60, 5 * intento))
                continue
        if part.stat().st_size == esperado and oid and sha256(part) != oid:
            log(f"SHA {rel}: no coincide, se descarga de nuevo")
            part.unlink()
            continue
        if part.stat().st_size == esperado:
            tmp = final.with_name(final.name + ".copiando")
            shutil.copyfile(part, tmp)
            for _ in range(30):  # Drive para escritorio tarda en informar el tamaño real
                if os.path.getsize(tmp) == esperado:
                    break
                time.sleep(2)
            else:
                log(
                    f"COPIA {rel}: Drive no informa el tamaño correcto tras 60 s; queda el .part local para otro intento"
                )
                return "fallo"
            tmp.replace(final)
            part.unlink()
            return "ok"
        log(f"TAMANO {rel}: {part.stat().st_size} != {esperado}")
    return "fallo"


def main():
    filas = list(csv.DictReader(open(BASE / "salida" / "inventario_mp4.csv", encoding="utf-8")))
    # Orden de descarga: prueba filtrada, violencia de entrenamiento y normales muestreados.
    prueba = [
        r for r in filas if r["split"] == "test" and (r["normal"] == "1" or r["amplio"] == "1")
    ]
    viol_tr = [r for r in filas if r["split"] == "train" and r["amplio"] == "1"]
    norm_tr = sorted(
        (r for r in filas if r["split"] == "train" and r["normal"] == "1"), key=lambda r: r["rel"]
    )
    elegidos = random.Random(SEMILLA).sample(norm_tr, N_NORMALES)
    with open(
        BASE / "salida" / "normales_train_elegidos.csv", "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(["orden", "rel", "bytes"])
        for k, r in enumerate(elegidos, 1):
            w.writerow([k, r["rel"], r["bytes"]])
    sel = prueba + viol_tr + elegidos
    total = sum(int(r["bytes"]) for r in sel)
    log(f"INICIO {len(sel)} archivos, {total / 1e9:.2f} GB")
    hecho, estados = [0], [None] * len(sel)

    def tarea(i, r):
        e = bajar(
            r["rel"], int(r["bytes"]), OUT / r["split"] / r["rel"], r["split"], r.get("sha256", "")
        )
        estados[i - 1] = dict(split=r["split"], rel=r["rel"], estado=e)
        with _LOCK:
            hecho[0] += int(r["bytes"]) if e in ("ok", "ya") else 0
        if e != "ya":
            log(
                f"{e.upper()} [{i}/{len(sel)}] {r['split']} {r['rel']} ({int(r['bytes']) / 1e6:.1f} MB) acumulado {hecho[0] / 1e9:.2f}/{total / 1e9:.2f} GB"
            )

    with ThreadPoolExecutor(HILOS) as ex:
        list(ex.map(lambda a: tarea(*a), enumerate(sel, 1)))
    with open(BASE / "salida" / "descarga_estado.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "rel", "estado"])
        w.writeheader()
        w.writerows(estados)
    n_f = sum(x["estado"] == "fallo" for x in estados)
    log(f"FIN completos {len(estados) - n_f}/{len(estados)}, fallidos {n_f}")


if __name__ == "__main__":
    main()
