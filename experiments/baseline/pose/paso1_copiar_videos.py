"""Copia los videos previos a la caché local para extraer poses sin cambiar sus identificadores."""

import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import movifed.modalities.video.esqueletos as E


def copiar(ruta_colab):
    origen = E.ruta_drive_previa(ruta_colab)
    destino = E.ruta_local_previa(ruta_colab)
    if destino.exists() and destino.stat().st_size == origen.stat().st_size:
        return 0
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    for intento in range(4):  # Drive para escritorio a veces falla bajo carga
        try:
            shutil.copyfile(origen, parcial)
            break
        except OSError:
            if intento == 3:
                raise
            time.sleep(5 * (intento + 1))
    parcial.replace(destino)
    return destino.stat().st_size


def main():
    man = E.MA.cargar_manifiesto("video")
    rutas = sorted(set(man.ruta_previa[man.fuente == "previa"]))
    print(f"{len(rutas)} videos previos", flush=True)
    t0, total, errores = time.time(), 0, []
    with ThreadPoolExecutor(6) as ex:
        fut = {ex.submit(copiar, r): r for r in rutas}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                total += f.result()
            except Exception as err:
                errores.append((fut[f], str(err)))
            if i % 250 == 0 or i == len(rutas):
                s = time.time() - t0
                print(
                    f"  {i}/{len(rutas)}  {total / 1e9:.2f} GB copiados  {s / 60:.1f} min",
                    flush=True,
                )
    if errores:
        for r, e in errores:
            print(f"ERROR {r}: {e}")
        raise SystemExit(f"{len(errores)} videos no se copiaron; relanzar continúa donde quedó.")
    print(f"Listo en {E.VIDEOS_PREVIOS}")


if __name__ == "__main__":
    main()
