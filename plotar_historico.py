"""Gera uma figura 2D a partir do JSON de uma missão."""

import json
from pathlib import Path

import matplotlib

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