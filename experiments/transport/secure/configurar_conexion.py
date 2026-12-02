"""Configura una conexión local de Flower en el archivo de usuario ~/.flwr/config.toml."""

import argparse
import tomllib
from pathlib import Path

import tomli_w

CONFIG = Path.home() / ".flwr" / "config.toml"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nombre", required=True)
    p.add_argument("--direccion", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ca", help="ca.crt con que el CLI verifica el certificado TLS del SuperLink")
    g.add_argument("--inseguro", action="store_true")
    a = p.parse_args()

    datos = tomllib.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
    sl = datos.setdefault("superlink", {})
    sl.setdefault("default", "local")
    con = {"address": a.direccion}
    if a.inseguro:
        con["insecure"] = True
    else:
        con["root-certificates"] = Path(a.ca).resolve().as_posix()
    sl[a.nombre] = con
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(tomli_w.dumps(datos), encoding="utf-8")
    print(f"[superlink.{a.nombre}] = {con} en {CONFIG}")


if __name__ == "__main__":
    main()
