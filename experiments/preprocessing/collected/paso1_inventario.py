"""Construye el inventario audiovisual y detecta duplicados mediante MD5.

Las escenas compartidas entre personas conservan un grupo de partición común para evitar fuga
entre splits.
"""

import hashlib
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import configs.collected as C

PATRON = re.compile(r"^P(\d+)_PER(\d*)_(DOME_)?([VN])(\d+)\s*(\(\d+\))?$", re.IGNORECASE)
EXTENSIONES = {".mp4", ".mov"}


def copiar_con_md5(origen, destino):
    """Copia por bloques calculando el MD5. Reanudable: si la copia ya existe con su .md5, la reusa."""
    marca = destino.with_name(destino.name + ".md5")
    if destino.exists() and marca.exists() and destino.stat().st_size == origen.stat().st_size:
        return marca.read_text().strip()
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")
    for intento in range(4):  # Drive para escritorio a veces falla al leer (Errno 22)
        try:
            h = hashlib.md5()
            with open(origen, "rb") as fi, open(parcial, "wb") as fo:
                while bloque := fi.read(8 << 20):
                    h.update(bloque)
                    fo.write(bloque)
            break
        except OSError:
            if intento == 3:
                raise
            time.sleep(5 * (intento + 1))
    parcial.replace(destino)
    marca.write_text(h.hexdigest())
    return h.hexdigest()


def cabecera(ruta):
    """Duración, fps, resolución, códec y si hay pista de audio (lee solo la cabecera)."""
    r = subprocess.run(
        [C.ffmpeg_exe(), "-hide_banner", "-i", str(ruta)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    txt = r.stderr
    info = {
        "duracion_s": None,
        "fps_origen": None,
        "ancho": None,
        "alto": None,
        "codec": None,
        "tiene_audio": " Audio: " in txt,
    }
    if m := re.search(r"Duration: (\d+):(\d+):([\d.]+)", txt):
        info["duracion_s"] = round(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), 2)
    if m := re.search(r"Video: (\w+).*?, (\d{2,5})x(\d{2,5})", txt):
        info["codec"], info["ancho"], info["alto"] = m[1], int(m[2]), int(m[3])
    if m := re.search(r"([\d.]+) fps", txt):
        info["fps_origen"] = float(m[1])
    return info


def interpretar(ruta):
    carpeta = ruta.parent.name
    fila = {
        "persona": int(carpeta[1:]),
        "carpeta": carpeta,
        "archivo": ruta.name,
        "extension": ruta.suffix.lower(),
        "notas": [],
    }
    m = PATRON.match(ruta.stem)
    if m is None:
        fila.update(persona_nombre=None, perspectiva=None, clase=None, num_evento=None, copia=None)
        fila["notas"].append("nombre no reconocido")
        return fila
    fila.update(persona_nombre=int(m[1]), clase=m[4].upper(), num_evento=int(m[5]), copia=m[6])
    if m[2]:
        fila["perspectiva"] = int(m[2])
    else:
        fila["perspectiva"] = 1 if fila["extension"] == ".mp4" else 2
        fila["notas"].append("perspectiva inferida por la extensión")
    if m[3]:
        fila["notas"].append("marca DOME en el nombre")
    if fila["persona_nombre"] != fila["persona"]:
        fila["notas"].append(f"el nombre dice P{fila['persona_nombre']:02d}")
    return fila


def aplicar_reglas(inv):
    inv["incluido"], inv["motivo"] = inv.clase.notna(), ""
    inv.loc[inv.clase.isna(), "motivo"] = "nombre no reconocido"

    # 1) Duplicados exactos dentro de una misma carpeta: se queda el de nombre "limpio"
    inv["_prioridad"] = inv.copia.notna().astype(int) * 2 + (
        inv.persona_nombre != inv.persona
    ).astype(int)
    for (_, _), g in inv[inv.incluido].groupby(["persona", "md5"]):
        if len(g) > 1:
            queda = g.sort_values(["_prioridad", "archivo"]).index[0]
            for i in g.index.drop(queda):
                inv.loc[i, ["incluido", "motivo"]] = [
                    False,
                    f"duplicado exacto de {inv.archivo[queda]} en la misma carpeta",
                ]

    # 2) Mismo contenido con etiquetas distintas
    for md5, g in inv[inv.incluido].groupby("md5"):
        if g.clase.nunique() > 1:
            conflicto = "contenido idéntico con etiquetas V y N: " + ", ".join(
                g.carpeta + "/" + g.archivo
            )
            mal_nombrados = g.index[g.persona_nombre != g.persona]
            inv.loc[mal_nombrados, ["incluido", "motivo"]] = [False, conflicto]
            resto = inv.loc[g.index.drop(mal_nombrados)]
            if resto.clase.nunique() > 1:
                inv.loc[resto.index, ["incluido", "motivo"]] = [False, conflicto]

    # 3) Notas: contenido compartido con otra persona y tomas adicionales
    ok = inv[inv.incluido]
    for md5, g in ok.groupby("md5"):
        if g.persona.nunique() > 1:
            for i in g.index:
                otras = sorted(set(g.persona) - {inv.persona[i]})
                inv.at[i, "notas"].append(
                    "contenido compartido con " + ", ".join(f"P{p:02d}" for p in otras)
                )
    for i in ok.index[ok.copia.notna()]:
        inv.at[i, "notas"].append("toma adicional del mismo evento")

    inv["evento"] = [
        f"P{p:02d}_{c}{n:02d}" if c else None
        for p, c, n in zip(inv.persona, inv.clase, inv.num_evento.fillna(0).astype(int))
    ]
    inv["etiqueta"] = (inv.clase == "V").astype(int)
    inv["grupo"] = grupos_de_particion(inv)
    inv["notas"] = inv.notas.map("; ".join)
    return inv.drop(columns="_prioridad")


def grupos_de_particion(inv):
    """Componentes conexas que unen las dos perspectivas de un evento y los archivos idénticos
    compartidos entre personas. Un grupo entero va siempre al mismo split."""
    padre = {}

    def raiz(x):
        padre.setdefault(x, x)
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    ok = inv[inv.incluido]
    for ev, md5 in zip(ok.evento, ok.md5):
        padre[raiz("ev:" + ev)] = raiz("md5:" + md5)
    nombres = {}
    return [
        nombres.setdefault(raiz("md5:" + m), f"G{len(nombres):03d}") if inc else None
        for m, inc in zip(inv.md5, inv.incluido)
    ]


def estimar(inv):
    ok = inv[inv.incluido].drop_duplicates("md5")
    dur = ok.duracion_s.fillna(0)
    ventanas = sum(len(C.inicios_ventana(int(d * C.FPS))) for d in dur)
    gb_clips = ventanas * C.FRAMES * C.RES * C.RES * 3 / 1e9
    frames_origen = (dur * ok.fps_origen.fillna(30)).sum()
    print(
        f"\nVideos únicos a decodificar: {len(ok)} ({dur.sum() / 3600:.2f} h de video, "
        f"{ok.bytes.sum() / 1e9:.2f} GB)"
    )
    print(f"Ventanas únicas de 3 s: ~{ventanas}  ->  clips en disco local: ~{gb_clips:.0f} GB")
    print(f"Sin pista de audio: {int((~ok.tiene_audio).sum())} videos")

    for nombre, fps_dec in (("GPU (NVDEC)", 600), ("CPU", 250)):
        m3 = frames_origen / fps_dec / 60 + gb_clips / 0.8 / 60
        print(f"Paso 3 (video) con {nombre}: ~{m3:.0f} min")
    print(f"Paso 4 (audio + YAMNet): ~{ventanas / 60 / 60 + len(ok) * 1.0 / 60 + 1:.0f} min")


def main():
    C.SALIDA.mkdir(exist_ok=True)
    rutas = sorted(p for p in C.VIDEOS_DRIVE.rglob("*") if p.suffix.lower() in EXTENSIONES)
    print(f"{len(rutas)} videos en {C.VIDEOS_DRIVE}")
    filas, t0, copiado = [], time.time(), 0
    for i, ruta in enumerate(rutas, 1):
        fila = interpretar(ruta)
        local = C.VIDEOS_LOCAL / fila["carpeta"] / fila["archivo"]
        fila["md5"] = copiar_con_md5(ruta, local)
        fila["bytes"] = local.stat().st_size
        fila["ruta_local"] = str(local)
        filas.append(fila)
        copiado += fila["bytes"]
        if i % 25 == 0 or i == len(rutas):
            seg = time.time() - t0
            print(
                f"  copiados {i}/{len(rutas)}  {copiado / 1e9:.2f} GB  {seg / 60:.1f} min  "
                f"({copiado / 1e6 / max(seg, 1e-6):.1f} MB/s)",
                flush=True,
            )
    with ThreadPoolExecutor(8) as ex:
        for fila, info in zip(filas, ex.map(lambda f: cabecera(f["ruta_local"]), filas)):
            fila.update(info)
    inv = aplicar_reglas(pd.DataFrame(filas))
    columnas = [
        "persona",
        "carpeta",
        "archivo",
        "evento",
        "clase",
        "etiqueta",
        "perspectiva",
        "grupo",
        "incluido",
        "motivo",
        "notas",
        "md5",
        "bytes",
        "duracion_s",
        "fps_origen",
        "ancho",
        "alto",
        "codec",
        "tiene_audio",
        "persona_nombre",
        "num_evento",
        "copia",
        "ruta_local",
    ]
    inv[columnas].to_csv(C.SALIDA / "inventario.csv", index=False, encoding="utf-8")

    ok = inv[inv.incluido]
    print(
        f"\nIncluidos: {len(ok)} de {len(inv)}  |  personas: {ok.persona.nunique()}  |  "
        f"V: {(ok.clase == 'V').sum()}  N: {(ok.clase == 'N').sum()}  |  grupos de partición: {ok.grupo.nunique()}"
    )
    excl = inv[~inv.incluido]
    if len(excl):
        print("Excluidos:")
        for _, r in excl.iterrows():
            print(f"  {r.carpeta}/{r.archivo}: {r.motivo}")
    print(
        f"Archivos con contenido compartido entre personas: {ok.notas.str.contains('compartido').sum()}"
    )
    estimar(inv)
    print(f"\nGuardado: {C.SALIDA / 'inventario.csv'}")


if __name__ == "__main__":
    main()
