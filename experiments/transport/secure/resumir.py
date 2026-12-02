"""Compara las mediciones locales de tráfico con y sin TLS y autenticación."""

import csv
import json

from movifed.paths import ROOT

SALIDA = ROOT / "experiments/transport/secure" / "salida"
NOMBRES = {"fisio": "Fisiológico 3A", "audio": "Audio (cabeza YAMNet)", "video": "Video (PoseTCN)"}


def kb(b):
    return f"{b / 1e6:.2f} MB" if b >= 1e6 else (f"{b / 1e3:.1f} kB" if b >= 1e3 else f"{b:.0f} B")


def leer(m, modo):
    f = SALIDA / f"medicion_red_{m}_K3_R5_{modo}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def eventos(m, modo):
    f = SALIDA / f"eventos_{m}_K3_R5_{modo}.csv"
    if not f.exists():
        return None
    with f.open(encoding="utf-8") as h:
        return list(csv.DictReader(h))


def main():
    md = [
        "| Modalidad | Pesos por mensaje | Bytes de la corrida sin TLS | Bytes con TLS + autenticación | Diferencia | Eventos registrados (TLS) |",
        "|---|---|---|---|---|---|",
    ]
    for m in NOMBRES:
        s, t = leer(m, "sin_tls"), leer(m, "tls_auth")
        ev = eventos(m, "tls_auth")
        if not (s and t and "corrida" in s and "corrida" in t):
            md.append(
                f"| {NOMBRES[m]} | — | {'falta' if not s else 'ok'} | {'falta' if not t else 'ok'} | — | — |"
            )
            continue
        # Bytes brutos entre las marcas: el descuento de reposo no sirve para comparar, porque con TLS el
        # "reposo" medido antes de la corrida incluye handshakes y registro de nodos y sobrecorrige
        bs, bt = s["corrida"]["bytes_total"], t["corrida"]["bytes_total"]
        pm = t.get("teorico", {}).get("bytes_pesos_por_mensaje")
        md.append(
            f"| {NOMBRES[m]} | {kb(pm) if pm else '—'} | {kb(bs)} | {kb(bt)} | {100 * (bt - bs) / bs:+.1f} % | "
            f"{len(ev) if ev else '—'} |"
        )
    md += [
        "",
        "Bytes de la corrida = tráfico hogar ↔ servidor (ambos sentidos, carga TCP) entre las marcas de inicio y fin "
        "de `flwr run`, sin descontar el reposo: con TLS, el reposo medido antes de la corrida incluye handshakes y "
        "registro de nodos, y descontarlo sobrecorrige. Las corridas con y sin TLS duran lo mismo (±1 s). "
        "K = 3 hogares, 5 rondas, loopback. Audio y video: pesos oficiales sin entrenamiento real (prueba de transporte).",
    ]
    (SALIDA / "resumen_transporte_seguro.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
