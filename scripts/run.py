"""Ejecuta un script del repositorio conservando sus argumentos originales."""

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "script", nargs="?", help="Ruta relativa a un archivo Python de experiments/"
    )
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    parser.add_argument("--list", action="store_true", help="Lista los ejecutores disponibles")
    args = parser.parse_args(argv)
    if args.list:
        for path in sorted((ROOT / "experiments").rglob("*.py")):
            if path.name != "__init__.py":
                print(path.relative_to(ROOT).as_posix())
        return
    if args.script is None:
        parser.error("indique un script o --list")
    path = (ROOT / args.script).resolve()
    if not path.is_relative_to(ROOT / "experiments") or path.suffix != ".py" or not path.is_file():
        parser.error("el script debe existir dentro de experiments/")
    # La instalación editable permite los imports desde cualquier directorio;
    # esta entrada funciona también antes de instalar el paquete.
    sys.path.insert(0, str(ROOT))
    sys.argv = [str(path), *args.arguments]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
