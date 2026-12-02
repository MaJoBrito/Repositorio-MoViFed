"""Fusión evidencial Dempster-Shafer entrenable (Han et al., 2022, TPAMI).

Las masas disponibles se combinan mediante comunalidades y transformadas de Möbius. Se mantienen
la confiabilidad por clase, la temperatura y el modality dropout del sistema externo.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import minimize

import movifed.second_case.external.config as _C

N_CLASES = len(_C.MARCO)  # 5 grupos de emoción
N_SUB = 1 << N_CLASES
OMEGA = N_SUB - 1
_CARD = np.array([bin(a).count("1") for a in range(N_SUB)])
# Matriz pignística: BetP(c) = Σ_{A ∋ c} m(A) / |A|
_BETP = np.zeros((N_SUB, N_CLASES))
for _a in range(1, N_SUB):
    for _c in range(N_CLASES):
        if _a >> _c & 1:
            _BETP[_a, _c] = 1.0 / _CARD[_a]


def mascara(clases):
    m = 0
    for c in clases:
        m |= 1 << int(c)
    return m


# Transformadas (vectorizadas sobre la primera dimensión)
def _comunalidad(m):
    """q(A) = Σ_{B ⊇ A} m(B)."""
    q = m.reshape((-1,) + (2,) * N_CLASES).copy()
    for ax in range(1, N_CLASES + 1):
        sl0 = [slice(None)] * (N_CLASES + 1)
        sl1 = list(sl0)
        sl0[ax], sl1[ax] = 0, 1
        q[tuple(sl0)] += q[tuple(sl1)]
    return q.reshape(-1, N_SUB)


def _masa_desde_q(q):
    m = q.reshape((-1,) + (2,) * N_CLASES).copy()
    for ax in range(1, N_CLASES + 1):
        sl0 = [slice(None)] * (N_CLASES + 1)
        sl1 = list(sl0)
        sl0[ax], sl1[ax] = 0, 1
        m[tuple(sl0)] -= m[tuple(sl1)]
    return m.reshape(-1, N_SUB)


def combinar(masas):
    """Regla de Dempster sobre una lista de arrays (R, 32). Devuelve (masa normalizada, conflicto K)."""
    q = None
    for m in masas:
        qm = _comunalidad(m)
        q = qm if q is None else q * qm
    mc = _masa_desde_q(q)
    K = np.clip(mc[:, 0], 0.0, 1.0 - 1e-9)
    mc[:, 0] = 0.0
    mc = np.clip(mc, 0.0, None) / (1.0 - K)[:, None]
    return mc, K


def pignistica(m):
    p = m @ _BETP
    return p / p.sum(1, keepdims=True)


# Metamodelo
class MetamodeloEvidencial:
    """
    mapeos: {modalidad: {clase_local: [códigos de emoción 0..8]}}  (el orden de las clases locales es el del dict)
    """

    def __init__(
        self,
        mapeos: dict,
        l2: float = 1e-2,
        temperatura: bool = True,
        max_subconjuntos: int | None = None,
        semilla: int = 0,
    ):
        self.mapeos = {m: dict(c) for m, c in mapeos.items()}
        self.modalidades = list(self.mapeos)
        self.clases = {m: list(c) for m, c in self.mapeos.items()}
        self.mask = {m: np.array([mascara(v) for v in c.values()]) for m, c in self.mapeos.items()}
        self.l2, self.usar_T, self.max_sub, self.semilla = (
            l2,
            temperatura,
            max_subconjuntos,
            semilla,
        )
        self.r = {m: np.full(len(self.clases[m]), 0.5) for m in self.modalidades}
        self.T = {m: 1.0 for m in self.modalidades}
        self.entrenado = False
        self.historial = {}

    def _tam(self):
        return [len(self.clases[m]) + int(self.usar_T) for m in self.modalidades]

    def _desempaquetar(self, theta):
        r, T, i = {}, {}, 0
        for m in self.modalidades:
            k = len(self.clases[m])
            r[m] = 1.0 / (1.0 + np.exp(-theta[i : i + k]))
            i += k
            if self.usar_T:
                T[m] = float(np.exp(np.clip(theta[i], -2.5, 2.5)))
                i += 1
            else:
                T[m] = 1.0
        return r, T

    def _empaquetar(self):
        th = []
        for m in self.modalidades:
            r = np.clip(self.r[m], 1e-4, 1 - 1e-4)
            th += list(np.log(r / (1 - r)))
            if self.usar_T:
                th.append(np.log(self.T[m]))
        return np.array(th)

    def masa_modalidad(self, mod, P, r=None, T=None):
        """P: (R, K_mod) probabilidades locales → masas (R, 32)."""
        r = self.r[mod] if r is None else r
        T = self.T[mod] if T is None else T
        P = np.clip(np.asarray(P, float), 1e-9, 1.0)
        if T != 1.0:
            P = P ** (1.0 / T)
        P = P / P.sum(1, keepdims=True)
        w = P * r[None, :]
        M = np.zeros((len(P), N_SUB))
        for k, a in enumerate(self.mask[mod]):
            M[:, a] += w[:, k]
        M[:, OMEGA] += 1.0 - w.sum(1)
        return M

    def _fusionar(self, entradas, r=None, T=None):
        """entradas: {mod: (R, K_mod)} con TODAS las filas disponibles para esas modalidades."""
        masas = [
            self.masa_modalidad(m, P, None if r is None else r[m], None if T is None else T[m])
            for m, P in entradas.items()
        ]
        mc, K = combinar(masas)
        return pignistica(mc), mc[:, OMEGA], K, mc

    def agregar_fija(self, mod, mapeo, r, T=1.0):
        """Añade una modalidad con confiabilidad FIJA (no aprendida), p. ej. el texto: su r viene de la validación
        del modelo en su propio corpus, porque los datos actuados no sirven para estimarla."""
        self.mapeos[mod] = dict(mapeo)
        self.modalidades = list(self.mapeos)
        self.clases[mod] = list(mapeo)
        self.mask[mod] = np.array([mascara(v) for v in mapeo.values()])
        self.r[mod] = np.asarray(r, float)
        self.T[mod] = float(T)
        self.fijas = getattr(self, "fijas", set()) | {mod}
        return self

    def predecir(self, entradas: dict, descuento: dict | None = None):
        """
        entradas: {modalidad: probs (K_mod,) o (R, K_mod)}; las modalidades ausentes se omiten o se pasan como None.
        descuento: {modalidad: factor 0–1} que multiplica su confiabilidad en esta predicción (p. ej. confianza ASR).
        Devuelve dict con p9 = p (R,5 grupos), u (R,), K (R,), y la contribución individual de cada modalidad.
        """
        if descuento:
            r0 = dict(self.r)
            self.r = {
                m: (v * float(np.clip(descuento.get(m, 1.0), 0, 1))) for m, v in self.r.items()
            }
            try:
                return self.predecir(entradas)
            finally:
                self.r = r0
        ent = {
            m: np.atleast_2d(np.asarray(p, float))
            for m, p in entradas.items()
            if p is not None and m in self.mapeos and np.all(np.isfinite(np.asarray(p, float)))
        }
        if not ent:
            n = 1
            return {
                "p9": np.full((n, N_CLASES), 1.0 / N_CLASES),
                "p": np.full((n, N_CLASES), 1.0 / N_CLASES),
                "u": np.ones(n),
                "K": np.zeros(n),
                "modalidades": [],
                "individual": {},
            }
        p9, u, K, _ = self._fusionar(ent)
        indiv = {}
        for m, P in ent.items():
            pm, um, _, _ = self._fusionar({m: P})
            indiv[m] = {"p9": pm, "u": um}
        return {"p9": p9, "p": p9, "u": u, "K": K, "modalidades": list(ent), "individual": indiv}

    def _subconjuntos(self, disponibles, rng):
        subs = [s for k in range(1, len(disponibles) + 1) for s in combinations(disponibles, k)]
        if self.max_sub and len(subs) > self.max_sub:
            completo = subs[-1]
            idx = rng.choice(len(subs) - 1, self.max_sub - 1, replace=False)
            subs = [completo] + [subs[i] for i in idx]
        return subs

    def _preparar(self, datos, y_grupo):
        """Agrupa las filas por subconjunto de modalidades (para vectorizar)."""
        rng = np.random.default_rng(self.semilla)
        n = len(y_grupo)
        disp = np.column_stack(
            [
                np.zeros(n, bool) if datos.get(m) is None else np.all(np.isfinite(datos[m]), axis=1)
                for m in self.modalidades
            ]
        )
        lotes = {}
        for i in range(n):
            mods = tuple(m for j, m in enumerate(self.modalidades) if disp[i, j])
            for s in self._subconjuntos(mods, rng):
                lotes.setdefault(s, []).append(i)
        self._lotes = [(s, np.array(ix)) for s, ix in lotes.items()]
        self._datos, self._G = datos, y_grupo
        self._n_filas = sum(len(ix) for _, ix in self._lotes)

    def _perdida(self, theta):
        r, T = self._desempaquetar(theta)
        ll = 0.0
        for s, ix in self._lotes:
            p9, _, _, _ = self._fusionar({m: self._datos[m][ix] for m in s}, r, T)
            pg = (p9 * self._G[ix]).sum(1)  # prob. del GRUPO real (Calma, Alegría, ...)
            ll -= np.log(np.clip(pg, 1e-9, 1)).sum()
        return ll / self._n_filas + self.l2 * np.sum(theta**2)

    def entrenar(self, datos: dict, y: np.ndarray, grupos: dict, maxiter: int = 200, verbose=False):
        """
        datos: {modalidad: array (N, K_mod) con NaN en las filas donde la modalidad falta}
        y: códigos de emoción 0..8 del protocolo (N,)
        grupos: {nombre: [códigos]} en el MISMO orden que el marco (config.GRUPOS): el grupo i es el elemento i
        """
        G = np.zeros((len(y), N_CLASES))
        for i, cods in enumerate(grupos.values()):
            G[np.isin(np.asarray(y), cods), i] = 1
        datos = {
            m: (None if datos.get(m) is None else np.asarray(datos[m], float))
            for m in self.modalidades
        }
        self._preparar(datos, G)
        th0 = np.zeros(sum(self._tam()))
        self.trayectoria = [th0.copy()]  # θ en cada iteración (curva de pérdida)
        res = minimize(
            self._perdida,
            th0,
            method="L-BFGS-B",
            options={"maxiter": maxiter},
            callback=lambda th: self.trayectoria.append(np.array(th, copy=True)),
        )
        self.r, self.T = self._desempaquetar(res.x)
        self.entrenado = True
        self.historial = {
            "perdida_final": float(res.fun),
            "iteraciones": int(res.nit),
            "filas": self._n_filas,
            "subconjuntos": {"+".join(s): int(len(ix)) for s, ix in self._lotes},
        }
        if verbose:
            print(
                f"  metamodelo: pérdida {res.fun:.4f} | {res.nit} iteraciones | {self._n_filas} filas"
            )
        del self._lotes, self._datos, self._G
        return self

    def perdida_trayectoria(self, datos: dict, y: np.ndarray, grupos: dict):
        """Log-loss (sin L2) del grupo real en cada iteración del entrenamiento, sobre `datos` con modality dropout.
        Con los datos de entrenamiento da la curva de entrenamiento; con los de la participante excluida, la de
        validación."""
        G = np.zeros((len(y), N_CLASES))
        for i, cods in enumerate(grupos.values()):
            G[np.isin(np.asarray(y), cods), i] = 1
        datos = {
            m: (None if datos.get(m) is None else np.asarray(datos[m], float))
            for m in self.modalidades
            if m in self.mapeos and m not in getattr(self, "fijas", set())
        }
        l2, self.l2 = self.l2, 0.0
        self._preparar(datos, G)
        try:
            return [float(self._perdida(th)) for th in self.trayectoria]
        finally:
            self.l2 = l2
            del self._lotes, self._datos, self._G

    def resumen(self):
        filas = []
        for m in self.modalidades:
            for c, r in zip(self.clases[m], self.r[m]):
                filas.append(
                    {
                        "modalidad": m,
                        "clase": c,
                        "confiabilidad_r": float(r),
                        "temperatura_T": self.T[m],
                    }
                )
        return filas
