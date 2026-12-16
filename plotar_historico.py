"""Gera uma figura 2D a partir do JSON de uma missão."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MAX_PASSO_TRAJETORIA_M = 4


def _filtrar_saltos(pontos):
    """Remove poses não finitas e saltos incompatíveis com uma amostra."""
    validos = []
    anterior = None
    for ponto in pontos:
        if ponto is None:
            continue
        x, y = ponto.get("x_m"), ponto.get("y_m")
        if x is None or y is None:
            continue
        x, y = float(x), float(y)
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if (
            anterior is not None
            and np.hypot(x - anterior[0], y - anterior[1]) > MAX_PASSO_TRAJETORIA_M
        ):
            continue
        validos.append(ponto)
        anterior = (x, y)
    return validos


def _remover_prefixo_antes_do_inicio(pontos, inicio, tolerancia_m=0.25):
    """Descarta poses de odometria anteriores à inicialização da missão."""
    for indice, ponto in enumerate(pontos):
        if ponto is None:
            continue
        x, y = ponto.get("x_m"), ponto.get("y_m")
        if x is None or y is None:
            continue
        if np.hypot(float(x) - inicio["x_m"], float(y) - inicio["y_m"]) <= tolerancia_m:
            return pontos[indice:]
    return pontos


def calcular_distancia_percorrida(caminho_json):
    """Retorna em metros a distância acumulada pela odometria no histórico."""
    caminho_json = Path(caminho_json)
    with caminho_json.open(encoding="utf-8") as arquivo:
        historico = json.load(arquivo)

    amostras = historico.get("amostras", [])
    pontos = [amostra.get("odometria") for amostra in amostras]
    inicio = historico.get("inicio")
    if inicio is not None:
        pontos = _remover_prefixo_antes_do_inicio(pontos, inicio)

    distancia_total = 0.0
    anterior = (
        (float(inicio["x_m"]), float(inicio["y_m"]))
        if inicio is not None
        else None
    )
    for ponto in pontos:
        if ponto is None or ponto.get("x_m") is None or ponto.get("y_m") is None:
            anterior = None
            continue

        x, y = float(ponto["x_m"]), float(ponto["y_m"])
        if not np.isfinite(x) or not np.isfinite(y):
            anterior = None
            continue

        atual = (x, y)
        if anterior is not None:
            passo = float(np.hypot(x - anterior[0], y - anterior[1]))
            if passo <= MAX_PASSO_TRAJETORIA_M:
                distancia_total += passo
        anterior = atual

    return distancia_total


def _trajetoria_xy(pontos):
    """Converte poses em coordenadas, abrindo lacunas nos saltos impossíveis."""
    xs, ys = [], []
    anterior = None
    for ponto in pontos:
        if ponto is None:
            xs.append(np.nan)
            ys.append(np.nan)
            continue

        x, y = ponto.get("x_m"), ponto.get("y_m")
        if x is None or y is None:
            xs.append(np.nan)
            ys.append(np.nan)
            continue
        x, y = float(x), float(y)
        if not np.isfinite(x) or not np.isfinite(y):
            xs.append(np.nan)
            ys.append(np.nan)
            continue
        if (
            anterior is not None
            and np.hypot(x - anterior[0], y - anterior[1]) > MAX_PASSO_TRAJETORIA_M
        ):
            xs.append(np.nan)
            ys.append(np.nan)
            continue
        xs.append(x)
        ys.append(y)
        anterior = (x, y)

    return xs, ys


def _extrair_orientacoes(pontos):
    """Retorna posições e ângulos válidos para desenhar as setas de pose."""
    xs, ys, thetas = [], [], []
    anterior = None
    for ponto in pontos:
        if ponto is None:
            continue
        x, y = ponto.get("x_m"), ponto.get("y_m")
        if x is None or y is None:
            continue
        x, y = float(x), float(y)
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if (
            anterior is not None
            and np.hypot(x - anterior[0], y - anterior[1]) > MAX_PASSO_TRAJETORIA_M
        ):
            continue
        anterior = (x, y)

        if ponto.get("theta_rad") is not None:
            theta = float(ponto["theta_rad"])
        elif ponto.get("theta_deg") is not None:
            theta = float(np.radians(ponto["theta_deg"]))
        else:
            continue
        if np.isfinite(theta):
            xs.append(x)
            ys.append(y)
            thetas.append(theta)
    return xs, ys, thetas


def _plotar_setas_orientacao(ax, pontos, cor, label=None, zorder=5):
    xs, ys, thetas = _extrair_orientacoes(pontos)
    if not xs:
        return
    comprimento = 0.08
    ax.quiver(
        xs,
        ys,
        comprimento * np.cos(thetas),
        comprimento * np.sin(thetas),
        angles="xy",
        scale_units="xy",
        scale=1,
        color=cor,
        alpha=0.65,
        width=0.003,
        zorder=zorder,
        label=label,
    )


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
        rota_x = ([float(inicio["x_m"])] if inicio else []) + wx
        rota_y = ([float(inicio["y_m"])] if inicio else []) + wy
        ax.plot(rota_x, rota_y, linestyle="--", color="tab:orange",
                label="Rota planejada", zorder=4)
        ax.scatter(wx, wy, marker="s", color="tab:orange",
                   label="Waypoints", zorder=4)
        # pontos_waypoint = [
        #     {"x_m": ponto[0], "y_m": ponto[1], "theta_deg": ponto[2]}
        #     for ponto in waypoints
        #     if len(ponto) > 2
        # ]
        # _plotar_setas_orientacao(
        #     ax, pontos_waypoint, "darkorange", label="Orientação waypoint"
        # )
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
        if chave == "odometria" and inicio is not None:
            pontos = _remover_prefixo_antes_do_inicio(pontos, inicio)
        if any(p is not None for p in pontos):
            xs, ys = _trajetoria_xy(pontos)
            ax.plot(xs, ys, linestyle=estilo, color=cor, linewidth=1.5,
                    label=rotulo)

    camera = _filtrar_saltos(historico.get("medidas_camera", []))
    if camera:
        aceitas = [p for p in camera if p.get("passou_gate_ekf") is True]
        rejeitadas = [p for p in camera if p.get("passou_gate_ekf") is False]
        sem_gate = [p for p in camera if p.get("passou_gate_ekf") is None]
        if aceitas:
            xs, ys = _trajetoria_xy(aceitas)
            ax.scatter(xs, ys,
                       s=12, alpha=0.45, color="tab:purple",
                       label="Câmera (passou gate EKF)")
        if rejeitadas:
            xs, ys = _trajetoria_xy(rejeitadas)
            ax.scatter(xs, ys,
                       s=20, alpha=0.5, marker="x", color="gray",
                       label="Câmera (rejeitada pelo gate EKF)")
        if sem_gate:
            xs, ys = _trajetoria_xy(sem_gate)
            ax.scatter(xs, ys,
                       s=12, alpha=0.45, color="tab:purple",
                       label="Câmera (missão sem EKF)")

    convergencias = historico.get("convergencias_waypoints", [])
    finais = []
    # ekf_convergido = []
    # odometria_convergida = []
    for evento in convergencias:
        pose = evento.get("ekf_estimado") or evento.get("odometria")
        alvo = evento.get("alvo")
        # pose_ekf = evento.get("ekf_estimado")
        # pose_odometria = evento.get("odometria")
        # pose = pose_ekf or pose_odometria
        if pose is not None and alvo is not None:
            distancia = np.hypot(
                pose["x_m"] - alvo["x_m"], pose["y_m"] - alvo["y_m"]
            )
            if distancia > MAX_PASSO_TRAJETORIA_M:
                continue
        finais.append(pose)
    finais = [p for p in finais if p is not None]
    if finais:
        ax.scatter([p["x_m"] for p in finais], [p["y_m"] for p in finais],
                   marker="*", s=140, color="gold", edgecolors="black",
                   label="Posição ao convergir (EKF/odometria)", zorder=6)
    # _plotar_setas_orientacao(
    #     ax, ekf_convergido, "tab:green",
    #     label="Orientação EKF ao convergir", zorder=7
    # )
    # _plotar_setas_orientacao(
    #     ax, odometria_convergida, "tab:red",
    #     label="Orientação odometria ao convergir", zorder=7
    # )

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
    camera = _filtrar_saltos(camera)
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
        validas = _filtrar_saltos([
            {**amostra, **amostra[chave]} for amostra in validas
        ])
        if len(validas) < 2:
            continue

        tempos = np.asarray(
            [amostra["timestamp_monotonic_s"] for amostra in validas], dtype=float
        )
        x_robo = np.asarray([amostra["x_m"] for amostra in validas], dtype=float)
        y_robo = np.asarray([amostra["y_m"] for amostra in validas], dtype=float)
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
        camera = _filtrar_saltos(camera)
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
        validas = _filtrar_saltos([
            {**amostra, **amostra[chave]} for amostra in validas
        ])
        if not validas:
            continue

        tempos = np.asarray(
            [amostra["timestamp_monotonic_s"] for amostra in validas], dtype=float
        )
        x = np.asarray([amostra["x_m"] for amostra in validas], dtype=float)
        y = np.asarray([amostra["y_m"] for amostra in validas], dtype=float)
        if "theta_rad" in validas[0]:
            theta = np.degrees(np.unwrap(np.asarray(
                [amostra["theta_rad"] for amostra in validas], dtype=float
            )))
        else:
            theta = np.degrees(np.unwrap(np.radians(np.asarray(
                [amostra["theta_deg"] for amostra in validas], dtype=float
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
    amostras = _filtrar_saltos([
        {**amostra, **amostra["ekf_estimado"]}
        for amostra in amostras
        if amostra.get("ekf_estimado") is not None
    ])
    amostras.sort(key=lambda amostra: amostra["timestamp_monotonic_s"])
    if not amostras:
        return None

    validas = []
    for amostra in amostras:
        matriz_p = np.asarray(amostra.get("P_estimado"), dtype=float)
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


if __name__ == "__main__":
    var = "teste_final/POSICAO_SEM_EKF/historico_trajetoria_20261216_104834.json"
    plotar_historico(var)
    plotar_distancias_camera(var)
    plotar_componentes_pose_tempo(var)
    print(calcular_distancia_percorrida(var))