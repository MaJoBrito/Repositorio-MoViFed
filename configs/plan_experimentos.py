"""Planes de simulación por algoritmo, heterogeneidad y modalidades incompletas.

La sensibilidad a μ es una comparación adicional; no selecciona el valor de FedProx con el test.
"""

MODALIDADES = [
    "fisio",
    "audio_xdv",
]  # El video vigente (PoseTCN) se simula en experiments/federated/pose
ALFAS = [100.0, 1.0, 0.5]
TASAS = [0.2, 0.4, 0.6, 0.8]


def _alfas(mod):
    return [1.0] if mod == "fisio" else ALFAS  # El fisiológico se reparte por sujeto, sin alfa


def bloque1():
    plan = []
    for mod in MODALIDADES:
        for alfa in _alfas(mod):
            for algo in ("fedavg", "fedprox"):
                plan.append(dict(modalidad=mod, K=10, alfa=alfa, tasa=0.0, rep=0, algoritmo=algo))
        plan.append(
            dict(modalidad=mod, K=10, alfa=100.0, tasa=0.0, rep=0, algoritmo="centralizado")
        )
    return plan


def bloque2(algoritmo="fedavg", reps=None):
    # El video tiene una repetición; el plan no estima su variabilidad entre repeticiones.
    reps = reps or {"fisio": 5, "audio_xdv": 5, "video": 1}
    plan = []
    for mod in MODALIDADES:
        for alfa in _alfas(mod):
            for tasa in TASAS:
                for rep in range(reps[mod]):
                    plan.append(
                        dict(
                            modalidad=mod, K=10, alfa=alfa, tasa=tasa, rep=rep, algoritmo=algoritmo
                        )
                    )
    return plan


def bloque3(algoritmo="fedavg"):
    return [
        dict(modalidad=mod, K=K, alfa=1.0, tasa=0.0, rep=0, algoritmo=algoritmo)
        for mod in MODALIDADES
        for K in (3, 5)
    ]


def sensibilidad_mu():
    return [
        dict(modalidad="audio_xdv", K=10, alfa=1.0, tasa=0.0, rep=0, algoritmo="fedprox", mu=mu)
        for mu in (0.001, 0.1)
    ]


if __name__ == "__main__":
    for nombre, plan in [
        ("bloque1", bloque1()),
        ("bloque2", bloque2()),
        ("bloque3", bloque3()),
        ("sens_mu", sensibilidad_mu()),
    ]:
        por_mod = {m: sum(1 for p in plan if p["modalidad"] == m) for m in MODALIDADES}
        print(f"{nombre}: {len(plan)} corridas {por_mod}")
