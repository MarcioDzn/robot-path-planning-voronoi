"""Gera uma figura 2D a partir do JSON de uma missão."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plotar_historico(caminho_json):
    """Plota rota planejada e trajetórias registradas; retorna o PNG gerado."""
    caminho_json = Path(caminho_json)
    with caminho_json.open(encoding="utf-8") as arquivo:
        historico = json.load(arquivo)

    fig, ax = plt.subplots(figsize=(10, 8))

    inicio = historico.get("inicio")
    if inicio:
        ax.scatter(inicio["x_m"], inicio["y_m"], marker="D", s=80,
                   color="black", label="Início", zorder=5)

    waypoints = historico.get("waypoints", [])
    if waypoints:
        wx = [float(ponto[0]) for ponto in waypoints]
        wy = [float(ponto[1]) for ponto in waypoints]
        ax.plot(wx, wy, linestyle="--", marker="s", color="tab:orange",
                label="Waypoints planejados", zorder=4)
        for indice, (x, y) in enumerate(zip(wx, wy), start=1):
            ax.annotate(str(indice), (x, y), xytext=(5, 5),
                        textcoords="offset points", color="darkorange")

    amostras = historico.get("amostras", [])
    estilos = (
        ("ekf_predito", "EKF predito", "tab:blue", ":"),
        ("ekf_estimado", "EKF estimado", "tab:green", "-"),
        ("odometria", "Odometria", "tab:red", "-"),
    )
    for chave, rotulo, cor, estilo in estilos:
        pontos = [amostra.get(chave) for amostra in amostras]
        pontos = [p for p in pontos if p is not None]
        if pontos:
            ax.plot([p["x_m"] for p in pontos], [p["y_m"] for p in pontos],
                    linestyle=estilo, color=cor, linewidth=1.5, label=rotulo)

    camera = historico.get("medidas_camera", [])
    if camera:
        aceitas = [p for p in camera if p.get("passou_gate_ekf") is True]
        rejeitadas = [p for p in camera if p.get("passou_gate_ekf") is False]
        sem_gate = [p for p in camera if p.get("passou_gate_ekf") is None]
        if aceitas:
            ax.scatter([p["x_m"] for p in aceitas], [p["y_m"] for p in aceitas],
                       s=12, alpha=0.45, color="tab:purple",
                       label="Câmera (passou gate EKF)")
        if rejeitadas:
            ax.scatter([p["x_m"] for p in rejeitadas], [p["y_m"] for p in rejeitadas],
                       s=20, alpha=0.5, marker="x", color="gray",
                       label="Câmera (rejeitada pelo gate EKF)")
        if sem_gate:
            ax.scatter([p["x_m"] for p in sem_gate], [p["y_m"] for p in sem_gate],
                       s=12, alpha=0.45, color="tab:purple",
                       label="Câmera (missão sem EKF)")

    convergencias = historico.get("convergencias_waypoints", [])
    finais = [
        evento.get("ekf_estimado") or evento.get("odometria")
        for evento in convergencias
    ]
    finais = [p for p in finais if p is not None]
    if finais:
        ax.scatter([p["x_m"] for p in finais], [p["y_m"] for p in finais],
                   marker="*", s=140, color="gold", edgecolors="black",
                   label="Posição ao convergir (EKF/odometria)", zorder=6)

    modo = historico.get("modo", "missão")
    ax.set_title(f"Trajetória do robô e waypoints ({modo})")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    caminho_png = caminho_json.with_suffix(".png")
    fig.savefig(caminho_png, dpi=160)
    plt.close(fig)
    return caminho_png


def plotar_distancias_camera(caminho_json):
    """Plota distância 2D câmera-EKF e câmera-odometria ao longo do tempo."""
    caminho_json = Path(caminho_json)
    with caminho_json.open(encoding="utf-8") as arquivo:
        historico = json.load(arquivo)

    camera = [
        ponto for ponto in historico.get("medidas_camera", [])
        if ponto.get("timestamp_monotonic_s") is not None
        and ponto.get("x_m") is not None
        and ponto.get("y_m") is not None
    ]
    amostras = [
        amostra for amostra in historico.get("amostras", [])
        if amostra.get("timestamp_monotonic_s") is not None
    ]
    if not camera or len(amostras) < 2:
        return None

    camera.sort(key=lambda ponto: ponto["timestamp_monotonic_s"])
    amostras.sort(key=lambda amostra: amostra["timestamp_monotonic_s"])
    tempo_origem = camera[0]["timestamp_monotonic_s"]
    tempo_camera = np.asarray(
        [ponto["timestamp_monotonic_s"] for ponto in camera], dtype=float
    )
    x_camera = np.asarray([ponto["x_m"] for ponto in camera], dtype=float)
    y_camera = np.asarray([ponto["y_m"] for ponto in camera], dtype=float)

    fig, (ax_dist, ax_rms) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True
    )
    series_plotadas = 0

    for chave, rotulo, cor in (
        ("ekf_estimado", "EKF–câmera", "tab:blue"),
        ("odometria", "Odometria–câmera", "tab:orange"),
    ):
        validas = [
            amostra for amostra in amostras
            if amostra.get(chave) is not None
            and amostra[chave].get("x_m") is not None
            and amostra[chave].get("y_m") is not None
        ]
        if len(validas) < 2:
            continue

        tempos = np.asarray(
            [amostra["timestamp_monotonic_s"] for amostra in validas], dtype=float
        )
        x_robo = np.asarray([amostra[chave]["x_m"] for amostra in validas], dtype=float)
        y_robo = np.asarray([amostra[chave]["y_m"] for amostra in validas], dtype=float)
        tempos, indices_unicos = np.unique(tempos, return_index=True)
        x_robo = x_robo[indices_unicos]
        y_robo = y_robo[indices_unicos]
        if len(tempos) < 2:
            continue

        dentro_intervalo = (tempo_camera >= tempos[0]) & (tempo_camera <= tempos[-1])
        if not np.any(dentro_intervalo):
            continue

        t = tempo_camera[dentro_intervalo]
        erro_x = x_camera[dentro_intervalo] - np.interp(t, tempos, x_robo)
        erro_y = y_camera[dentro_intervalo] - np.interp(t, tempos, y_robo)
        distancia = np.hypot(erro_x, erro_y)
        rms_final = float(np.sqrt(np.mean(distancia**2)))
        rms_acumulado = np.sqrt(
            np.cumsum(distancia**2) / np.arange(1, len(distancia) + 1)
        )
        t_relativo = t - tempo_origem

        ax_dist.plot(t_relativo, distancia, color=cor, linewidth=1.2,
                     label=rotulo)
        ax_rms.plot(t_relativo, rms_acumulado, color=cor, linewidth=1.5,
                    label=f"RMS {rotulo} (final {rms_final:.4f} m)")
        ax_rms.axhline(rms_final, color=cor, linestyle="--", alpha=0.6)
        series_plotadas += 1

    if series_plotadas == 0:
        plt.close(fig)
        return None

    ax_dist.set_title("Distância câmera–estimativas do robô")
    ax_dist.set_ylabel("Distância 2D (m)")
    ax_dist.grid(True, alpha=0.3)
    ax_dist.legend(loc="best")

    ax_rms.set_xlabel("Tempo desde a primeira medição da câmera (s)")
    ax_rms.set_ylabel("RMS acumulado da distância (m)")
    ax_rms.grid(True, alpha=0.3)
    ax_rms.legend(loc="best")

    fig.tight_layout()
    caminho_png = caminho_json.with_name(
        f"{caminho_json.stem}_distancias_camera_estimativas.png"
    )
    fig.savefig(caminho_png, dpi=160)
    plt.close(fig)
    return caminho_png


def plotar_componentes_pose_tempo(caminho_json):
    """Compara x, y e orientação da câmera, EKF e odometria ao longo do tempo."""
    caminho_json = Path(caminho_json)
    with caminho_json.open(encoding="utf-8") as arquivo:
        historico = json.load(arquivo)

    series = []

    camera = [
        ponto for ponto in historico.get("medidas_camera", [])
        if ponto.get("timestamp_monotonic_s") is not None
        and all(ponto.get(chave) is not None for chave in ("x_m", "y_m", "theta_rad"))
    ]
    if camera:
        camera.sort(key=lambda ponto: ponto["timestamp_monotonic_s"])
        series.append((
            "Câmera", "tab:green", "-",
            np.asarray([p["timestamp_monotonic_s"] for p in camera], dtype=float),
            np.asarray([p["x_m"] for p in camera], dtype=float),
            np.asarray([p["y_m"] for p in camera], dtype=float),
            np.degrees(np.unwrap(np.asarray([p["theta_rad"] for p in camera], dtype=float))),
        ))

    amostras = sorted(
        [a for a in historico.get("amostras", [])
         if a.get("timestamp_monotonic_s") is not None],
        key=lambda amostra: amostra["timestamp_monotonic_s"],
    )
    for chave, rotulo, cor, estilo in (
        ("ekf_estimado", "EKF", "tab:blue", "-"),
        ("odometria", "Odometria", "tab:orange", "--"),
    ):
        validas = [
            amostra for amostra in amostras
            if amostra.get(chave) is not None
            and all(amostra[chave].get(campo) is not None
                    for campo in ("x_m", "y_m"))
            and ("theta_rad" in amostra[chave] or "theta_deg" in amostra[chave])
        ]
        if not validas:
            continue

        tempos = np.asarray(
            [amostra["timestamp_monotonic_s"] for amostra in validas], dtype=float
        )
        x = np.asarray([amostra[chave]["x_m"] for amostra in validas], dtype=float)
        y = np.asarray([amostra[chave]["y_m"] for amostra in validas], dtype=float)
        if "theta_rad" in validas[0][chave]:
            theta = np.degrees(np.unwrap(np.asarray(
                [amostra[chave]["theta_rad"] for amostra in validas], dtype=float
            )))
        else:
            theta = np.degrees(np.unwrap(np.radians(np.asarray(
                [amostra[chave]["theta_deg"] for amostra in validas], dtype=float
            ))))

        series.append((rotulo, cor, estilo, tempos, x, y, theta))

    if not series:
        return None

    tempo_origem = min(serie[3][0] for serie in series)
    fig, eixos = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    componentes = (
        (4, "x (m)"),
        (5, "y (m)"),
        (6, "Orientação $\\theta$ (graus, desembrulhada)"),
    )
    for eixo, (indice, rotulo_eixo) in zip(eixos, componentes):
        for nome, cor, estilo, tempos, x, y, theta in series:
            valores = (x, y, theta)[indice - 4]
            tempo_plot = tempos - tempo_origem
            eixo.plot(
                tempo_plot,
                valores,
                color=cor,
                linestyle=estilo,
                marker="." if nome == "Câmera" else None,
                markersize=3,
                linewidth=1.1,
                label=nome,
            )
        eixo.set_ylabel(rotulo_eixo)
        eixo.grid(True, alpha=0.3)
        eixo.legend(loc="best")

    modo = historico.get("modo", "missão")
    eixos[0].set_title(f"Componentes da pose ao longo do tempo ({modo})")
    eixos[-1].set_xlabel("Tempo desde a primeira amostra (s)")
    fig.tight_layout()

    caminho_png = caminho_json.with_name(
        f"{caminho_json.stem}_componentes_pose_tempo.png"
    )
    fig.savefig(caminho_png, dpi=160)
    plt.close(fig)
    return caminho_png


def plotar_incerteza_ekf(caminho_json):
    """Cria uma figura independente com a incerteza posterior do EKF."""
    caminho_json = Path(caminho_json)
    with caminho_json.open(encoding="utf-8") as arquivo:
        historico = json.load(arquivo)

    if historico.get("modo") != "ekf":
        return None

    amostras = [
        amostra for amostra in historico.get("amostras", [])
        if amostra.get("timestamp_monotonic_s") is not None
        and amostra.get("ekf_estimado") is not None
        and amostra.get("P_estimado") is not None
    ]
    amostras.sort(key=lambda amostra: amostra["timestamp_monotonic_s"])
    if not amostras:
        return None

    validas = []
    for amostra in amostras:
        matriz_p = np.asarray(amostra["P_estimado"], dtype=float)
        if matriz_p.shape == (3, 3):
            validas.append((amostra, matriz_p))
    if not validas:
        return None

    tempos = np.asarray(
        [amostra["timestamp_monotonic_s"] for amostra, _ in validas], dtype=float
    )
    tempos_relativos = tempos - tempos[0]
    poses = [amostra["ekf_estimado"] for amostra, _ in validas]
    x = np.asarray([pose["x_m"] for pose in poses], dtype=float)
    y = np.asarray([pose["y_m"] for pose in poses], dtype=float)
    theta = np.degrees(np.unwrap(np.asarray(
        [pose["theta_rad"] for pose in poses], dtype=float
    )))

    variancias = np.asarray([np.diag(matriz_p) for _, matriz_p in validas], dtype=float)
    desvios = np.sqrt(np.maximum(variancias, 0.0))
    desvios[:, 2] = np.degrees(desvios[:, 2])

    fig, eixos = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    componentes = (
        (x, desvios[:, 0], "x (m)"),
        (y, desvios[:, 1], "y (m)"),
        (theta, desvios[:, 2], "Orientação $\\theta$ (graus, desembrulhada)"),
    )
    for eixo, (media, sigma, rotulo) in zip(eixos, componentes):
        eixo.plot(tempos_relativos, media, color="tab:blue", label="EKF estimado")
        eixo.fill_between(
            tempos_relativos,
            media - 2.0 * sigma,
            media + 2.0 * sigma,
            color="tab:blue",
            alpha=0.2,
            label="Faixa ±2σ (~95%)",
        )
        eixo.set_ylabel(rotulo)
        eixo.grid(True, alpha=0.3)
        eixo.legend(loc="best")

    eixos[0].set_title("Incerteza posterior do EKF")
    eixos[-1].set_xlabel("Tempo desde a primeira amostra do EKF (s)")
    fig.tight_layout()

    caminho_png = caminho_json.with_name(
        f"{caminho_json.stem}_incerteza_ekf.png"
    )
    fig.savefig(caminho_png, dpi=160)
    plt.close(fig)
    return caminho_png