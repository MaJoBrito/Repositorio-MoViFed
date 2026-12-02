"""Consulta el inventario público de videos XD-Violence y sus tamaños de descarga."""

import csv
import json
import urllib.request
import urllib.parse

from movifed.paths import DATA_ROOT

REPO = "jherng/xd-violence"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data/video"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/data/"
OUT = DATA_ROOT / "video/xd_violence/salida"


def main():
    OUT.mkdir(exist_ok=True)

    def get_json(url):
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.load(r), r.headers.get("Link")

    def listar(path_url):
        """Lista recursiva paginada (cabecera Link rel=next)."""
        items, url = [], path_url + "?recursive=true&expand=false"
        while url:
            data, link = get_json(url)
            items += data
            url = None
            if link and 'rel="next"' in link:
                url = link.split(";")[0].strip("<> ")
        return items

    def leer_lista(nombre):
        with urllib.request.urlopen(RAW + nombre, timeout=60) as r:
            return [
                linea.split()[0].removesuffix(".mp4") + ".mp4"
                for linea in r.read().decode().splitlines()
                if linea.strip()
            ]

    def codigos(nombre):
        c = nombre.rsplit("_label_", 1)[1].removesuffix(".mp4").split("-")
        return [x for x in c if x != "0"]

    def main():
        items = [i for i in listar(API) if i["type"] == "file" and i["path"].endswith(".mp4")]
        # Tamaño real: LFS size si existe
        size = {
            i["path"].removeprefix("data/video/"): (i.get("lfs") or {}).get("size", i["size"])
            for i in items
        }
        sha = {
            i["path"].removeprefix("data/video/"): (i.get("lfs") or {}).get("oid", "")
            for i in items
        }
        print("mp4 en el repo:", len(size))
        filas = []
        for split, lista in (("test", "test_list.txt"), ("train", "train_list.txt")):
            for rel in leer_lista(lista):
                c = codigos(rel)
                normal = c == ["A"]
                estricto = bool(c) and all(x in ("B1", "B5") for x in c)
                amplio = any(x in ("B1", "B5") for x in c)
                filas.append(
                    dict(
                        split=split,
                        rel=rel,
                        codigos="-".join(c),
                        bytes=size.get(rel, ""),
                        sha256=sha.get(rel, ""),
                        en_repo=rel in size,
                        normal=int(normal),
                        estricto=int(estricto),
                        amplio=int(amplio),
                    )
                )
        with open(OUT / "inventario_mp4.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
        res = []
        for split in ("test", "train"):
            for grupo in ("normal", "estricto", "amplio", "todos"):
                sel = [r for r in filas if r["split"] == split and (grupo == "todos" or r[grupo])]
                b = sum(r["bytes"] or 0 for r in sel)
                falt = sum(not r["en_repo"] for r in sel)
                res.append(
                    dict(
                        split=split,
                        grupo=grupo,
                        n=len(sel),
                        sin_tamano=falt,
                        bytes=b,
                        GB=round(b / 1e9, 2),
                    )
                )
        with open(OUT / "resumen_tamanos.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0]))
            w.writeheader()
            w.writerows(res)
        for r in res:
            print(r)

    if __name__ == "__main__":
        main()


if __name__ == "__main__":
    main()
