"""Comprueba fuentes, enlaces y contenido publicable sin ejecutar experimentos."""

import ast
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {
    ".git",
    ".work",
    ".cache",
    ".ruff_cache",
    ".pytest_cache",
    "__pycache__",
    "data",
    "artifacts",
    "build",
    "dist",
    "salida",
    "checkpoints",
    "manifiestos",
    "logs",
    "logits",
    "datos_replay",
    "modelos_fusion",
    "credenciales",
    "certificados",
}
PUBLIC_SUFFIXES = {".py", ".ipynb", ".md", ".txt", ".toml", ".cff"}
CREDENTIALS = re.compile(
    r"hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9_-]{25,}|"
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
)
ABSOLUTE_PATH = re.compile(r"(?:\b[A-Za-z]:[\\/]|/(?:content|home|Users)/)")


def public_files(root):
    """Omite los contenedores de entradas y productos excluidos de publicación."""
    for base, dirs, names in os.walk(root):
        dirs[:] = [
            name
            for name in dirs
            if name not in EXCLUDED
            and not name.startswith((".venv", "venv", "resultados"))
            and not name.endswith(".egg-info")
        ]
        for name in sorted(names):
            if name not in {"desktop.ini", ".DS_Store"}:
                yield Path(base) / name


def public_names(module_file):
    """Inspecciona declaraciones sin importar el módulo."""
    symbols = set()
    for node in ast.walk(ast.parse(module_file.read_text(encoding="utf8"))):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            symbols.add(node.id)
        elif isinstance(node, ast.ImportFrom):
            symbols.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            symbols.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    return symbols


def notebook_errors(notebook):
    """Comprueba salidas y metadatos que no son necesarios para ejecutar las celdas."""
    errors = []
    metadata = notebook.get("metadata", {})
    if set(metadata) - {"kernelspec", "language_info"}:
        errors.append("metadatos adicionales del entorno")
    if set(metadata.get("kernelspec", {})) - {"name", "display_name", "language"}:
        errors.append("metadatos adicionales del kernel")
    for index, cell in enumerate(notebook.get("cells", [])):
        if set(cell.get("metadata", {})) - {"tags"}:
            errors.append(f"metadatos adicionales en celda {index}")
        if cell.get("cell_type") == "code" and (
            cell.get("outputs") or cell.get("execution_count") is not None
        ):
            errors.append(f"salidas o ejecución almacenada en celda {index}")
    if ABSOLUTE_PATH.search(json.dumps(metadata, ensure_ascii=False)):
        errors.append("ruta de equipo en metadatos")
    return errors


def internal_import_errors(node, root, symbols_cache):
    if isinstance(node, ast.ImportFrom) and not node.level and node.module:
        names = [node.module]
    elif isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    else:
        return []
    errors = []
    for name in names:
        if name.split(".")[0] not in {"movifed", "experiments", "configs"}:
            continue
        target = root.joinpath(*name.split("."))
        module_file = target.with_suffix(".py")
        if not module_file.exists():
            module_file = target / "__init__.py"
        if not module_file.exists() and not target.is_dir():
            errors.append(f"módulo inexistente: {name}")
            continue
        if isinstance(node, ast.ImportFrom):
            if module_file.exists() and module_file not in symbols_cache:
                symbols_cache[module_file] = public_names(module_file)
            symbols = symbols_cache.get(module_file, set())
            for alias in node.names:
                child = target / alias.name
                if (
                    alias.name != "*"
                    and alias.name not in symbols
                    and not (child.with_suffix(".py").exists() or child.is_dir())
                ):
                    errors.append(f"símbolo inexistente: {name}.{alias.name}")
    return errors


def check(root=ROOT):
    errors, source_count, notebook_count = [], 0, 0
    symbols_cache = {}
    required = {
        "README.md",
        "CITATION.cff",
        ".gitignore",
        "requirements.txt",
        "docs/PROTOCOL.md",
        "docs/DATASETS.md",
        "docs/REPRODUCIBILITY.md",
    }
    for relative in sorted(required):
        if not (root / relative).is_file():
            errors.append(f"Falta archivo de publicación: {relative}")
    for path in sorted(public_files(root)):
        relative = path.relative_to(root)
        if path.name != ".gitignore" and path.suffix not in PUBLIC_SUFFIXES:
            errors.append(f"Archivo ajeno a la publicación: {relative}")
            continue
        try:
            text = path.read_text(encoding="utf8")
        except UnicodeError:
            errors.append(f"Archivo binario o codificación inesperada: {relative}")
            continue
        if CREDENTIALS.search(text):
            errors.append(f"Patrón de credencial o clave privada: {relative}")
        if path.suffix == ".md":
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                target = target.strip("<>").split("#", 1)[0]
                if target and not re.match(r"[a-zA-Z]+:", target):
                    if not (path.parent / target).exists():
                        errors.append(f"Enlace local inexistente: {relative}: {target}")
        if path.suffix == ".cff":
            for field in ("cff-version", "message", "type", "title", "authors"):
                if not re.search(rf"^{field}:\s*\S", text, re.MULTILINE) and field != "authors":
                    errors.append(f"Campo CFF ausente: {field}")
            if not re.search(r"^authors:\s*\n\s+-", text, re.MULTILINE):
                errors.append("CITATION.cff no declara autores")
        if path.suffix not in {".py", ".ipynb"}:
            continue
        source_count += 1
        if path.suffix == ".ipynb":
            notebook_count += 1
            notebook = json.loads(text)
            errors.extend(f"{relative}: {error}" for error in notebook_errors(notebook))
            sources = [
                "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
            ]
        else:
            sources = [text]
        for source in sources:
            try:
                compile(source, str(relative), "exec", dont_inherit=True)
                tree = ast.parse(source)
            except SyntaxError as error:
                errors.append(f"{relative}: {error}")
                continue
            for node in ast.walk(tree):
                errors.extend(
                    f"{relative}: {error}"
                    for error in internal_import_errors(node, root, symbols_cache)
                )
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if ABSOLUTE_PATH.search(node.value):
                        errors.append(f"Ruta absoluta fija: {relative}: {node.lineno}")
    return errors, source_count, notebook_count


def main():
    errors, sources, notebooks = check()
    for error in errors:
        print(error)
    if errors:
        raise SystemExit(1)
    print(f"Correcto: {sources} fuentes, incluidos {notebooks} notebooks sin salidas.")


if __name__ == "__main__":
    main()
