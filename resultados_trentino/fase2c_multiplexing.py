"""
fase2c_multiplexing.py
Fase 2 (ampliacion): asignacion de RRH consciente del perfil de 24 h para aprovechar el multiplexing gain.

Hasta ahora el balanceo mira la carga a UNA hora (la hora pico). El multiplexing gain depende del dia completo:
si las RRH de un pool no tienen el pico a la misma hora, el pool necesita menos capacidad que la suma de los
picos de sus RRH. Aqui se prueban dos asignaciones que miran las 24 h (el retardo sigue siendo restriccion dura):

  "Daily-peak balancing"  cada RRH va al pool (alcanzable) en el que el pico diario resultante es menor.
                          Equilibra los picos de los pools.
  "Min. capacity"         cada RRH va al pool (alcanzable) en el que menos sube el pico diario del pool, es decir,
                          donde mas se aprovecha que su pico no coincida con el del pool. Minimiza la suma de picos
                          (la capacidad total) pero no cuida el equilibrio.

Se comparan con "Distance only" y con el balanceo por trafico a la hora pico (el actual), sobre los pools iniciales
y sobre los finales (tras el refuerzo con BBU nuevas de fase2b).

Ademas hace un barrido de sensibilidad para ver QUE haria falta para que el multiplexing gain fuera mayor:
  1) perfiles mas "picudos" (valles mas profundos, mismo pico): exponente gamma sobre el perfil normalizado;
  2) cada celda con su propio horario: desfase aleatorio del perfil de cada RRH (sigma en horas);
  3) cada celda con su propia curva: ruido aleatorio hora a hora respecto al perfil medio.

Uso: python fase2c_multiplexing.py   (usa los parametros f2_* de config.py)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fase1_min_delay as f1
import fase2_load_balancing as f2
import fase2b_refuerzo_bbu as b

cfg = f2.cfg
RT, US = f2.RT_MAX, f2.US_POR_KM

ETAPAS = ["Distance only", "Load balancing (15:00)", "Daily-peak balancing", "Min. capacity"]
COLORES = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c"]


# ---------------- Asignacion consciente del perfil ----------------
def asignar_perfil(D, alc, L, modo):
    """Asignacion dentro del retardo maximo mirando las 24 h. modo = "pico" (minimiza el pico resultante)
    o "capacidad" (minimiza lo que sube el pico del pool). Mismo orden que el balanceo por trafico:
    primero las RRH con una sola opcion, despues de menos a mas opciones, a igualdad las de mayor pico."""
    n, k = alc.shape
    n_opc = alc.sum(axis=1)
    pico_rrh = L.max(axis=1)
    asig = -np.ones(n, dtype=int)
    perfil = np.zeros((k, L.shape[1]))
    for i in np.where(n_opc == 1)[0]:
        j = int(alc[i].argmax())
        asig[i] = j
        perfil[j] += L[i]
    resto = np.where(n_opc > 1)[0]
    dmin = np.where(alc, D, np.inf).min(axis=1)
    for i in resto[np.lexsort((dmin[resto], -pico_rrh[resto], n_opc[resto]))]:
        cand = np.where(alc[i])[0]
        nuevo = (perfil[cand] + L[i]).max(axis=1)
        if modo == "pico":
            claves = (D[i, cand], nuevo)
        else:
            claves = (D[i, cand], nuevo, nuevo - perfil[cand].max(axis=1))
        j = int(cand[np.lexsort(claves)[0]])
        asig[i] = j
        perfil[j] += L[i]
    return asig


def evaluar_reparto(D, asig, carga_hora, L):
    """Metricas de un reparto: equilibrio a la hora pico, equilibrio de los picos de pool, capacidad y multiplexing gain."""
    e = b.estado(D, asig, carga_hora, L)
    m = b.multiplexing(asig, L, D.shape[1])
    pk = m["pico_pool"]
    return dict(pools=e["pools"], cv_hora_pico=e["cv_carga"], cv_picos_pool=pk.std() / pk.mean(),
                max_sobre_media_picos=pk.max() / pk.mean(), dist_media_km=e["dist_media_km"],
                retardo_max_us=e["retardo_max_us"], cap_sin_pooling_mbph=m["cap_sin"], cap_con_pooling_mbph=m["cap_con"],
                mux_gain=m["mux_global"], horas_pico_distintas=e["horas_pico_distintas"])


def repartos(D, asig_dist, L, carga_hora):
    alc = 2 * D * US <= RT
    return {ETAPAS[0]: asig_dist,
            ETAPAS[1]: f2.asignar_balanceo(D, alc, carga_hora, "carga"),
            ETAPAS[2]: asignar_perfil(D, alc, L, "pico"),
            ETAPAS[3]: asignar_perfil(D, alc, L, "capacidad")}, alc


# ---------------- Sensibilidad: que haria falta para mas ganancia ----------------
def perfiles_picudos(perfiles, gamma):
    """Mismo pico y misma hora de pico, pero valles mas profundos: p' = pico * (p / pico)^gamma."""
    return {k: v.max() * (v / v.max()) ** gamma for k, v in perfiles.items()}


def barrido(D, alc, tipos, perfiles, factor, rng_seed=7):
    filas = []

    def una(etiqueta, valor, L):
        hora = int(L.sum(axis=0).argmax())
        carga_h = L[:, hora]
        reparto = [("Load balancing (15:00)", f2.asignar_balanceo(D, alc, carga_h, "carga")),
                   ("Daily-peak balancing", asignar_perfil(D, alc, L, "pico")),
                   ("Min. capacity", asignar_perfil(D, alc, L, "capacidad"))]
        cota = L.max(axis=1).sum() / L.sum(axis=0).max()            # todas las RRH en un unico pool
        for nombre, a in reparto:
            m = b.multiplexing(a, L, D.shape[1])
            filas.append(dict(experimento=etiqueta, valor=valor, algoritmo=nombre, mux_gain=m["mux_global"], cota_un_pool=cota,
                              cv_picos_pool=m["pico_pool"].std() / m["pico_pool"].mean()))

    L0 = b.perfil_24h(tipos, perfiles, factor)
    for g in [1, 2, 3, 4]:                                             # 1) perfiles mas picudos
        una("Peakier profiles (gamma)", g, b.perfil_24h(tipos, perfiles_picudos(perfiles, g), factor))
    for t in [0, 1, 2, 3, 4]:                                          # 2) desfase aleatorio por celda (horas)
        sh = np.round(np.random.default_rng(rng_seed).normal(0, t, len(L0))).astype(int) if t > 0 else np.zeros(len(L0), int)
        una("Own schedule per cell (sigma, hours)", t, np.array([np.roll(L0[i], sh[i]) for i in range(len(L0))]))
    for sg in [0.0, 0.1, 0.2, 0.3, 0.5]:                               # 3) ruido hora a hora por celda
        ruido = np.random.default_rng(rng_seed).lognormal(-sg * sg / 2, sg, L0.shape) if sg > 0 else 1.0
        una("Own curve per cell (hourly noise sigma)", sg, L0 * ruido)
    return pd.DataFrame(filas)


# ---------------- Figuras ----------------
def fig_6a(T):
    sub = T[T.conjunto == "final"]
    casos = list(dict.fromkeys(sub.caso))
    medidas = [("mux_gain", "Multiplexing gain"), ("cv_hora_pico", "Imbalance at the peak hour (std / mean)"),
               ("cv_picos_pool", "Imbalance of the daily pool peaks (std / mean)"), ("dist_media_km", "Mean RRH-BBU distance (km)")]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8))
    w = 0.8 / len(ETAPAS)
    for ax, (col, tit) in zip(axs, medidas):
        for i, et in enumerate(ETAPAS):
            v = [sub[(sub.caso == c) & (sub.asignacion == et)][col].iloc[0] for c in casos]
            bar = ax.bar(np.arange(len(casos)) + (i - (len(ETAPAS) - 1) / 2) * w, v, w, label=et, color=COLORES[i])
            ax.bar_label(bar, fmt="%.3f" if col == "mux_gain" else "%.2f", fontsize=6)
        ax.set_xticks(np.arange(len(casos)))
        ax.set_xticklabels([f"{c}\n({sub[sub.caso == c].pools.iloc[0]} pools)" for c in casos], fontsize=8)
        ax.set_title(tit, fontsize=10)
        ax.grid(axis="y", alpha=.3)
        ax.set_axisbelow(True)
        if col == "mux_gain":
            ax.set_ylim(1.0, ax.get_ylim()[1] * 1.01)
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    axs[0].legend(fontsize=7, loc="upper left")
    f2.guardar(fig, "fase2_fig6a_asignacion_perfil.png")


def fig_6b(S):
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.6))
    cols = {"Load balancing (15:00)": "#d62728", "Daily-peak balancing": "#1f77b4", "Min. capacity": "#2ca02c"}
    paneles = [("Peakier profiles (gamma)", "(a) Peakier profiles: exponent gamma (1 = current)"),
               ("Own schedule per cell (sigma, hours)", "(b) Each cell with its own schedule: sigma of the shift (hours)"),
               ("Own curve per cell (hourly noise sigma)", "(c) Each cell with its own curve: sigma of the hourly noise")]
    for ax, (exp, xl) in zip(axs, paneles):
        g = S[S.experimento == exp]
        for alg, c in cols.items():
            gg = g[g.algoritmo == alg]
            ax.plot(gg.valor, gg.mux_gain, "o-", lw=2, color=c, label=alg)
        gg = g[g.algoritmo == "Load balancing (15:00)"]
        ax.plot(gg.valor, gg.cota_un_pool, "k--", lw=1.3, label="Upper bound (all RRH in one pool)")
        ax.set_xlabel(xl, fontsize=9)
        ax.grid(alpha=.3)
        ax.set_ylim(bottom=1.0)
    for ax in axs:
        ax.set_ylabel("Multiplexing gain")
    axs[0].legend(fontsize=8, loc="upper left")
    f2.guardar(fig, "fase2_fig6b_sensibilidad_multiplexing.png")


# ---------------- Programa principal ----------------
def main():
    r, P, P_real, idx_cand = f2.construir_escenario()
    D_cand = f1.distancias(P, P[idx_cand])
    esc = (r, P, P_real, idx_cand, D_cand)
    perfiles = f2.cargar_perfiles()
    factor = np.ones(len(r))
    if cfg.f2_variabilidad_carga > 0:
        factor = np.random.default_rng(f1.SEMILLA_TRAFICO + 1).lognormal(0, cfg.f2_variabilidad_carga, len(r))
    tipos = r.traffic_type.to_numpy()
    L = b.perfil_24h(tipos, perfiles, factor)
    hora = int(L.sum(axis=0).argmax()) if cfg.f2_hora == "auto" else int(cfg.f2_hora)
    D_full = f1.distancias(P, P[:len(P_real)])
    filas, sens = [], None
    for caso in cfg.f2_pools:
        res = f2.ejecutar_caso(cfg.f2_pools[caso], esc, perfiles, factor, hora)
        ref = b.reforzar(caso, res, D_full, res["carga"], P, r)
        conjuntos = {"initial": (res["D"], res["asig_dist"]),
                     "final": (ref["est"]["D"], None)}
        for nombre_c, (D, ad) in conjuntos.items():
            alc = 2 * D * US <= RT
            if ad is None:
                ad = f2.asignar_distancia(D, alc)
            rep, _ = repartos(D, ad, L, L[:, hora])
            for et, a in rep.items():
                filas.append(dict(caso=caso, conjunto=nombre_c, asignacion=et, **evaluar_reparto(D, a, L[:, hora], L)))
        if caso == f2.CASO_PRINCIPAL:
            sens = barrido(res["D"], res["alc"], tipos, perfiles, factor)
    T = pd.DataFrame(filas)
    T.to_csv("fase2c_asignaciones_perfil.csv", index=False)
    sens.to_csv("fase2c_sensibilidad_multiplexing.csv", index=False)
    fig_6a(T)
    fig_6b(sens)
    pd.set_option("display.width", 250)
    print("ASIGNACIONES (pools finales y iniciales)")
    print(T.drop(columns=["horas_pico_distintas"]).round(3).to_string(index=False))
    print("\nSENSIBILIDAD (caso principal, pools iniciales)")
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
