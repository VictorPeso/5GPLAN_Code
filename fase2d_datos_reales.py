"""
fase2d_datos_reales.py
Multiplexing gain con trafico REAL por celda (Telecom Italia Big Data Challenge, Trentino, nov-dic 2013),
comparado con los perfiles medios de la tesis que usa el resto del proyecto.

Idea: con los perfiles de la tesis todas las RRH de un tipo tienen exactamente la misma curva de 24 h, y el
multiplexing gain sale ~1.05 (ver fase2b/fase2c). Con curvas reales cada celda tiene la suya. Este script:
  1) Lee los ficheros diarios del dataset (tabulados, uno por dia) y calcula la curva media de 24 h de cada celda
     en dias laborables (columna de trafico de Internet, agregada de 10 min a 1 hora, hora local de Roma).
  2) Asigna a cada RRH la curva de una celda real elegida al azar (semilla fija).
  3) Repite el analisis del multiplexing gain con los MISMOS pools que el diseno final del proyecto
     (los de fase2b, calculados con los perfiles de la tesis), para las 4 asignaciones de fase2c.
  4) Guarda CSV y figuras con los dos conjuntos de datos lado a lado.

Datos: Harvard Dataverse, DOI 10.7910/DVN/QLCABU y 10.7910/DVN/EGZHFV (licencia ODbL). Descargar los ficheros
diarios "sms-call-internet-mi-AAAA-MM-DD.txt" de varios dias laborables (p. ej. lunes a viernes, 4 al 8 de
noviembre de 2013) y dejarlos en la carpeta  datos_telecom_italia/  junto a este script.

Los valores del dataset son "actividad" reescalada por una constante de Telecom Italia (no MB): sirven para la
FORMA de la curva, no para el volumen. Por defecto cada curva se reescala para tener la misma media diaria que
las del resto del proyecto (ESCALA="forma"); con ESCALA="real" se mantiene el volumen relativo entre celdas y se
reescala solo el total de la red.

Uso: python fase2d_datos_reales.py [--carpeta=datos_telecom_italia] [--escala=forma|real] [--min_trafico_pct=10]
"""
import sys
from pathlib import Path

CARPETA = "datos_telecom_italia"      # ficheros diarios del dataset
ESCALA = "forma"                      # "forma": misma media diaria por celda; "real": volumen relativo real
MIN_TRAFICO_PCT = 10                  # se descartan las celdas con menos trafico que este percentil (celdas vacias)
ZONA = "Europe/Rome"                  # hora local de los datos
SOLO_LABORABLES = True

# Parametros propios de este script (se quitan de sys.argv porque config.py rechaza los que no conoce)
_propios = [a for a in sys.argv[1:] if a.split("=", 1)[0] in ("--carpeta", "--escala", "--min_trafico_pct")]
for a in _propios:
    k, _, v = a.partition("=")
    if k == "--carpeta":
        CARPETA = v
    elif k == "--escala":
        ESCALA = v
    else:
        MIN_TRAFICO_PCT = float(v)
sys.argv = [x for x in sys.argv if x not in _propios]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fase1_min_delay as f1
import fase2_load_balancing as f2
import fase2b_refuerzo_bbu as b
import fase2c_multiplexing as c

cfg = f2.cfg
RT, US = f2.RT_MAX, f2.US_POR_KM



# ---------------- Lectura del dataset ----------------
def _layout(muestra):
    """Detecta el orden de columnas. Formato habitual: celda, tiempo(ms), pais, sms-in, sms-out, call-in, call-out, internet.
    Si el codigo de pais fuera la ultima columna, internet seria la 7a (indice 6)."""
    def parece_pais(col):
        v = pd.to_numeric(col, errors="coerce").dropna()
        return len(v) > 0 and (v == v.round()).all() and v.nunique() <= 80 and v.max() <= 999
    if parece_pais(muestra[2]):
        return 7
    if parece_pais(muestra[7]):
        return 6
    return 7


def curvas_por_celda(carpeta):
    """Matriz (celdas, 24) con la actividad media por hora local (dias laborables) y la lista de ids de celda."""
    archivos = sorted(p for p in Path(carpeta).glob("*") if p.suffix.lower() in (".txt", ".tsv", ".csv", ".tab"))
    if not archivos:
        raise SystemExit(f"No hay ficheros en '{carpeta}'. Descarga los ficheros diarios del dataset de Telecom Italia "
                         f"(ver el encabezado de este script) y dejalos en esa carpeta.")
    muestra = pd.read_csv(archivos[0], sep="\t", header=None, nrows=3000)
    icol = _layout(muestra)
    print(f"Datos: {len(archivos)} ficheros en '{carpeta}'; columna de Internet = {icol} (0 = primera)")
    trozos = []
    for f in archivos:
        d = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, icol], names=["celda", "ms", "internet"], dtype=str, low_memory=False)
        d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=["celda", "ms"])      # ignora una fila de cabecera si la hay
        d["celda"] = d["celda"].astype("int32")
        d["internet"] = d["internet"].fillna(0.0)
        t = pd.to_datetime(d["ms"], unit="ms", utc=True).dt.tz_convert(ZONA)
        d["fecha"], d["hora"], d["dia_semana"] = t.dt.date, t.dt.hour.astype("int8"), t.dt.dayofweek.astype("int8")
        if SOLO_LABORABLES:
            d = d[d.dia_semana < 5]
        trozos.append(d.groupby(["celda", "fecha", "hora"], as_index=False).internet.sum())
    t = pd.concat(trozos).groupby(["celda", "fecha", "hora"], as_index=False).internet.sum()
    dias = t.fecha.nunique()
    m = t.groupby(["celda", "hora"]).internet.mean().unstack("hora").reindex(columns=range(24))
    print(f"Dias usados: {dias} | celdas: {len(m)} | horas incompletas rellenadas con 0: {int(m.isna().sum().sum())}")
    return m.fillna(0.0).to_numpy(), m.index.to_numpy()


def asignar_curvas(n_rrh, curvas, L_ref, seed):
    """Cada RRH recibe la curva de una celda real al azar (con reemplazo), entre las celdas con trafico suficiente."""
    tot = curvas.sum(axis=1)
    validas = np.where(tot > np.percentile(tot, MIN_TRAFICO_PCT))[0]
    elegidas = np.random.default_rng(seed).choice(validas, size=n_rrh, replace=True)
    C = curvas[elegidas].copy()
    if ESCALA == "forma":
        C *= (L_ref.mean() / C.mean(axis=1, keepdims=True))       # misma media diaria que los perfiles del proyecto
    else:
        C *= L_ref.sum(axis=0).max() / C.sum(axis=0).max()        # solo se reescala el total de la red
    return C, elegidas


# ---------------- Figuras ----------------
def fig_7a(perfiles, C):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
    h = np.arange(24)
    col = {"residential": "#2ca02c", "office": "#1f77b4", "mixed": "#8c564b"}
    for k, v in perfiles.items():
        axs[0].plot(h, np.roll(v, 1), lw=2.2, color=col[k], label=k.capitalize())
    axs[0].set_title("(a) Profiles used so far: three average curves", fontsize=10)
    axs[0].set_ylabel("Load per RRH (MBph, scaled)")
    n = min(40, len(C))
    for i in np.random.default_rng(3).choice(len(C), n, replace=False):
        axs[1].plot(h, C[i], lw=.8, alpha=.45, color="#7f7f7f")
    axs[1].plot(h, C.mean(axis=0), lw=2.6, color="#d62728", label="Mean of all RRH")
    axs[1].set_title(f"(b) Real cells (Telecom Italia, Trentino): each RRH has its own curve ({n} shown)", fontsize=10)
    for ax in axs:
        ax.set_xlabel("Hour of the day")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    f2.guardar(fig, "fase2_fig7a_perfiles_tesis_vs_reales.png")


def fig_7b(T):
    casos = list(dict.fromkeys(T.caso))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    w = 0.8 / len(c.ETAPAS)
    for ax, (ds, tit) in zip(axs, [("Thesis profiles", "(a) Thesis profiles (3 average curves)"),
                                    ("Real cells (Telecom Italia)", "(b) Real cells: one curve per RRH")]):
        for i, et in enumerate(c.ETAPAS):
            v = [T[(T.datos == ds) & (T.caso == k) & (T.asignacion == et)].mux_gain.iloc[0] for k in casos]
            bar = ax.bar(np.arange(len(casos)) + (i - (len(c.ETAPAS) - 1) / 2) * w, v, w, label=et, color=c.COLORES[i])
            ax.bar_label(bar, fmt="%.3f", fontsize=7)
        cota = [T[(T.datos == ds) & (T.caso == k)].cota_un_pool.iloc[0] for k in casos]
        for j, cv in enumerate(cota):
            ax.plot([j - 0.4, j + 0.4], [cv, cv], "k--", lw=1.2, label="Upper bound (all RRH in one pool)" if j == 0 else None)
        ax.set_xticks(np.arange(len(casos)))
        ax.set_xticklabels([f"{k}\n({T[(T.datos == ds) & (T.caso == k)].pools.iloc[0]} pools)" for k in casos])
        ax.set_title(tit, fontsize=10)
        ax.grid(axis="y", alpha=.3)
        ax.set_axisbelow(True)
    tope = max(ax.get_ylim()[1] for ax in axs)                       # misma escala en los dos paneles
    for ax in axs:
        ax.set_ylim(1.0, tope * 1.05)
        ax.set_ylabel("Multiplexing gain")
    axs[0].legend(fontsize=7, loc="upper left")
    f2.guardar(fig, "fase2_fig7b_multiplexing_tesis_vs_reales.png")


def fig_7c(M_pool, curva, suma_picos, nombre, gain):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    h = np.arange(24)
    ax.plot(h, curva, lw=2.2, color="#1f77b4", label=f"Pool {nombre} load (sum of its RRH)")
    ax.axhline(curva.max(), color="#1f77b4", ls=":", lw=1.5, label=f"Peak of the pool load (with pooling): {curva.max():,.0f}")
    ax.axhline(suma_picos, color="#d62728", ls="--", lw=1.5, label=f"Sum of the RRH peaks (no pooling): {suma_picos:,.0f}")
    ax.set_ylim(0, suma_picos * 1.15)
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("Load (MBph)")
    ax.set_title(f"Real cells, pool with the highest gain ({gain:.2f})", fontsize=10)
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(alpha=.3)
    f2.guardar(fig, "fase2_fig7c_ejemplo_pool_reales.png")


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
    L_tesis = b.perfil_24h(tipos, perfiles, factor)
    curvas, ids = curvas_por_celda(CARPETA)
    L_real, _ = asignar_curvas(len(r), curvas, L_tesis, cfg.semilla)
    D_full = f1.distancias(P, P[:len(P_real)])
    hora_t = int(L_tesis.sum(axis=0).argmax()) if cfg.f2_hora == "auto" else int(cfg.f2_hora)
    print(f"Hora pico de la red: tesis {f2.hora_txt(hora_t)} | reales {f2.hora_txt(int(L_real.sum(axis=0).argmax()))}")
    filas, ejemplo = [], None
    for caso in cfg.f2_pools:
        res = f2.ejecutar_caso(cfg.f2_pools[caso], esc, perfiles, factor, hora_t)
        ref = b.reforzar(caso, res, D_full, res["carga"], P, r)        # diseno final del proyecto (perfiles de la tesis)
        D = ref["est"]["D"]
        alc = 2 * D * US <= RT
        ad = f2.asignar_distancia(D, alc)
        for nombre, L in [("Thesis profiles", L_tesis), ("Real cells (Telecom Italia)", L_real)]:
            hora = int(L.sum(axis=0).argmax())
            rep, _ = c.repartos(D, ad, L, L[:, hora])
            cota = L.max(axis=1).sum() / L.sum(axis=0).max()
            for et, a in rep.items():
                filas.append(dict(datos=nombre, caso=caso, asignacion=et, cota_un_pool=cota,
                                  **c.evaluar_reparto(D, a, L[:, hora], L)))
            if nombre.startswith("Real") and caso == f2.CASO_PRINCIPAL:
                a = rep[c.ETAPAS[3]]
                m = b.multiplexing(a, L, D.shape[1])
                j = int(m["mux_pool"].argmax())
                ejemplo = (m["perfil_pool"][j], m["suma_picos"][j], ref["etiquetas"][j], m["mux_pool"][j])
    T = pd.DataFrame(filas)
    T.to_csv("fase2d_multiplexing_tesis_vs_reales.csv", index=False)
    pd.DataFrame(L_real).to_csv("fase2d_perfiles_rrh_reales.csv", index=False)
    fig_7a(perfiles, L_real)
    fig_7b(T)
    fig_7c(None, *ejemplo)
    pd.set_option("display.width", 250)
    cols = ["datos", "caso", "asignacion", "pools", "mux_gain", "cota_un_pool", "cap_sin_pooling_mbph", "cap_con_pooling_mbph",
            "cv_hora_pico", "cv_picos_pool", "dist_media_km"]
    print(T[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
