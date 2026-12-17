import math
import time
import threading

import cv2
import numpy as np

from aux_class import Objeto
from calibracao import (
    Calibracao,
    adicionar_borda_preta,
    calibrar_xadrez,
    desenhar_referencial,
)
from proc_img import detectarFormas, detectarMarcadoresVermelhos, detectarMarcadoresAmarelos
from voronoi import (
    build_voronoi_roadmap,
    conectar_ao_roadmap,
    construir_obstaculos_dilatados,
    dijkstra_on_edges,
    extrair_contornos_sites,
)
from fusao import FusaoPose
from plotar_historico import (
    plotar_componentes_pose_tempo,
    plotar_distancias_camera,
    plotar_historico,
    plotar_incerteza_ekf,
)
import RF_posicao_rv as rv
import RF_postura_rv as rvp

CAM_INDEX = 0

IMAGEM_CALIBRACAO = "novo/xadrez6.png"
IMAGEM_PROCESSAMENTO = "novo/ang3.png"
LADO_QUADRADO_M = 3 / 100
ORIGEM_PIXELS = (90, 330)
INICIO_M = (-30.0 / 100, 23.0 / 100)
OBJETIVO_M = (1.75,-0.1) #(-55.0 / 100, 0.0 / 100)
RAIO_ROBO_M = 12.5 / 100

ENVIAR_PARA_ROBO = True
PORTA_SERIAL = "/dev/ttyUSB0"
BAUD_RATE = 115200
K_L = 0.75
K_THETA = 1.75
V_LIN_MAX = 0.722
V_ANG_MAX = 8.5
TOL_POSICAO_M = 0.02
PERIODO_CONTROLE_S = 0.005
TIMEOUT_MISSAO_S = 120.0

fusao = FusaoPose()

def simplificar_caminho(caminho_px, max_pontos=10):

    if len(caminho_px) <= max_pontos:
        return caminho_px

    pts = caminho_px.astype(np.float32).reshape(-1, 1, 2)
    
    epsilon = 1.0
    for _ in range(50): 
        aprox = cv2.approxPolyDP(pts, epsilon, closed=False)
        if len(aprox) <= max_pontos:
            break
        epsilon += 1.05  
        
    return aprox.reshape(-1, 2)


def formatar_waypoints(caminho_m):
    waypoints_formatados = []
    n_pts = len(caminho_m)
    for i in range(n_pts):
        x, y = caminho_m[i]           

        # robô não precisa saber da orientação
        waypoints_formatados.append((float(x), float(y)))
        
    
    # pegar angulo de cada waypoint
    for i in range(1, len(waypoints_formatados)):
        waypoint_prev = waypoints_formatados[i-1]
        waypoint_curr = waypoints_formatados[i]

        delta_x = waypoint_curr[0] - waypoint_prev[0]
        delta_y = waypoint_curr[1] - waypoint_prev[1]
        theta_rad = math.atan2(delta_y, delta_x)
        theta_deg = math.degrees(theta_rad)

        waypoints_formatados[i] = (
            waypoint_curr[0],
            waypoint_curr[1],
            theta_deg,
        )
    
    return waypoints_formatados


def desenhar_setas_waypoints(frame, caminho_px, waypoints_formatados, calibracao):
    """Desenha a orientação theta de cada waypoint sobre o ponto laranja."""
    for i, ponto_px in enumerate(caminho_px):
        theta = None

        if i < len(waypoints_formatados):
            waypoint = waypoints_formatados[i]
            if len(waypoint) >= 3:
                theta = waypoint[2]

        # O primeiro waypoint não possui theta em formatar_waypoints; usa
        # a orientação do segmento seguinte para representar a direção inicial.
        if theta is None and i == 0 and len(waypoints_formatados) >= 2:
            if len(waypoints_formatados[1]) >= 3:
                theta = waypoints_formatados[1][2]

        if theta is None:
            continue

        theta_rad = math.radians(theta)
        vetor_m = np.array((math.cos(theta_rad), math.sin(theta_rad)), dtype=float)
        vetor_px = (
            np.asarray(calibracao.m_para_pixel(*vetor_m, ORIGEM_PIXELS), dtype=float)
            - calibracao.m_para_pixel(0.0, 0.0, ORIGEM_PIXELS)
        )

        norma = np.linalg.norm(vetor_px)
        if norma < 1e-6:
            continue

        vetor_px = vetor_px / norma
        ponto = np.round(ponto_px).astype(int)
        inicio = np.round(ponto - 8.0 * vetor_px).astype(int)
        fim = np.round(ponto + 18.0 * vetor_px).astype(int)

        cv2.arrowedLine(
            frame,
            tuple(inicio),
            tuple(fim),
            (0, 133, 242),
            2,
            tipLength=0.35,
        )

        angulo_graus = theta
        texto = f"theta={angulo_graus:.1f} deg"
        posicao_texto = (
            int(np.clip(fim[0] + 8, 0, frame.shape[1] - 120)),
            int(np.clip(fim[1] - 8, 12, frame.shape[0] - 2)),
        )
        cv2.putText(
            frame,
            texto,
            posicao_texto,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 133, 242),
            1,
            cv2.LINE_AA,
        )


def controle_referencia_variavel_posicao(
    pose_atual,
    objetivo,
    k_l,
    k_theta,
    v_lin_max,
    v_ang_max,
    tol,
):
    """Calcula (velocidade linear, omega) para a pose atual e o alvo."""
    x, y, theta = pose_atual
    x_d, y_d = objetivo
    valores = (x, y, theta, x_d, y_d, k_l, k_theta, v_lin_max, v_ang_max, tol)
    if not all(math.isfinite(valor) for valor in valores):
        raise ValueError("Pose, objetivo e parâmetros devem ser valores finitos.")
    if k_l < 0 or k_theta < 0 or v_lin_max <= 0 or v_ang_max <= 0 or tol <= 0:
        raise ValueError("Ganhos não podem ser negativos; limites e tolerância devem ser positivos.")

    delta_x = x_d - x
    delta_y = y_d - y
    delta_l = math.hypot(delta_x, delta_y)

    if delta_l < tol:
        return 0.0, 0.0, True

    theta_d = math.atan2(delta_y, delta_x)
    delta_theta = math.atan2(
        math.sin(theta_d - theta),
        math.cos(theta_d - theta),
    )
    delta_l_proj = delta_l * math.cos(delta_theta)
    v_lin = k_l * delta_l_proj
    v_ang = k_theta * delta_theta

    v_lin = max(-v_lin_max, min(v_lin, v_lin_max))
    v_ang = max(-v_ang_max, min(v_ang, v_ang_max))
    return v_lin, v_ang, False


def enviar_missao_robo(
    ponto_robo,
    waypoints_formatados
):

    rv.iniciar(PORTA_SERIAL, BAUD_RATE)

    try:
        rv.set_new_pose(ponto_robo)
        rv.estado()
        fusao.iniciar(ponto_robo[0], ponto_robo[1], math.radians(ponto_robo[2]), None)
        fusao.iniciar_historico(waypoints_formatados, ponto_robo)
        
        rv.set_pose_provider(fusao.pose)
        rv.set_convergence_callback(fusao.registrar_convergencia_waypoint)
        rv.estado()
        rv.executar_trajetoria(waypoints_formatados, timeout_por_ponto=120.0)

    finally:
        rv.set_pose_provider(None)
        rv.set_convergence_callback(None)
        try:
            rv.parar()
        finally:
            try:
                rv.fechar()
            finally:
                caminho_historico = fusao.salvar_historico()
                print(f"Histórico salvo em: {caminho_historico}")
                try:
                    caminho_grafico = plotar_historico(caminho_historico)
                    print(f"Gráfico salvo em: {caminho_grafico}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico: {erro}")
                try:
                    caminho_distancias = plotar_distancias_camera(caminho_historico)
                    if caminho_distancias is None:
                        print("Gráfico de distâncias não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico de distâncias salvo em: {caminho_distancias}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de distâncias: {erro}")
                try:
                    caminho_pose_tempo = plotar_componentes_pose_tempo(caminho_historico)
                    if caminho_pose_tempo is None:
                        print("Gráfico temporal da pose não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico temporal da pose salvo em: {caminho_pose_tempo}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico temporal da pose: {erro}")
                try:
                    caminho_incerteza = plotar_incerteza_ekf(caminho_historico)
                    if caminho_incerteza is None:
                        print("Gráfico de incerteza não gerado: missão sem EKF ou sem covariância.")
                    else:
                        print(f"Gráfico de incerteza salvo em: {caminho_incerteza}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de incerteza: {erro}")

def enviar_missao_robo_SEM_EKF(
    ponto_robo,
    waypoints_formatados
):

    rv.iniciar(PORTA_SERIAL, BAUD_RATE)

    try:
        rv.set_new_pose(ponto_robo)
        rv.estado()
        fusao.iniciar_historico(waypoints_formatados, ponto_robo, com_ekf=False)
        rv.set_sample_callback(fusao.registrar_amostra_sem_ekf)
        rv.set_convergence_callback(fusao.registrar_convergencia_waypoint)
        rv.executar_trajetoria(waypoints_formatados, timeout_por_ponto=40.0)

    finally:
        rv.set_sample_callback(None)
        rv.set_convergence_callback(None)
        try:
            rv.parar()
        finally:
            try:
                rv.fechar()
            finally:
                caminho_historico = fusao.salvar_historico()
                print(f"Histórico salvo em: {caminho_historico}")
                try:
                    caminho_grafico = plotar_historico(caminho_historico)
                    print(f"Gráfico salvo em: {caminho_grafico}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico: {erro}")
                try:
                    caminho_distancias = plotar_distancias_camera(caminho_historico)
                    if caminho_distancias is None:
                        print("Gráfico de distâncias não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico de distâncias salvo em: {caminho_distancias}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de distâncias: {erro}")
                try:
                    caminho_pose_tempo = plotar_componentes_pose_tempo(caminho_historico)
                    if caminho_pose_tempo is None:
                        print("Gráfico temporal da pose não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico temporal da pose salvo em: {caminho_pose_tempo}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico temporal da pose: {erro}")
                try:
                    caminho_incerteza = plotar_incerteza_ekf(caminho_historico)
                    if caminho_incerteza is None:
                        print("Gráfico de incerteza não gerado: missão sem EKF ou sem covariância.")
                    else:
                        print(f"Gráfico de incerteza salvo em: {caminho_incerteza}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de incerteza: {erro}")

def enviar_missao_robo_postura(
    ponto_robo,
    waypoints_formatados
):

    rvp.iniciar(PORTA_SERIAL, BAUD_RATE)

    try:
        rvp.set_new_pose(ponto_robo)
        rvp.estado()
        fusao.iniciar(ponto_robo[0], ponto_robo[1], math.radians(ponto_robo[2]), np.deg2rad(1))
        fusao.iniciar_historico(waypoints_formatados, ponto_robo)
        
        rvp.set_pose_provider(fusao.pose)
        rvp.set_convergence_callback(fusao.registrar_convergencia_waypoint)
        rvp.estado()
        rvp.executar_trajetoria(waypoints_formatados, timeout_por_ponto=40.0)

    finally:
        rvp.set_pose_provider(None)
        rvp.set_convergence_callback(None)
        try:
            rvp.parar()
        finally:
            try:
                rvp.fechar()
            finally:
                caminho_historico = fusao.salvar_historico()
                print(f"Histórico salvo em: {caminho_historico}")
                try:
                    caminho_grafico = plotar_historico(caminho_historico)
                    print(f"Gráfico salvo em: {caminho_grafico}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico: {erro}")
                try:
                    caminho_distancias = plotar_distancias_camera(caminho_historico)
                    if caminho_distancias is None:
                        print("Gráfico de distâncias não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico de distâncias salvo em: {caminho_distancias}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de distâncias: {erro}")
                try:
                    caminho_pose_tempo = plotar_componentes_pose_tempo(caminho_historico)
                    if caminho_pose_tempo is None:
                        print("Gráfico temporal da pose não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico temporal da pose salvo em: {caminho_pose_tempo}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico temporal da pose: {erro}")
                try:
                    caminho_incerteza = plotar_incerteza_ekf(caminho_historico)
                    if caminho_incerteza is None:
                        print("Gráfico de incerteza não gerado: missão sem EKF ou sem covariância.")
                    else:
                        print(f"Gráfico de incerteza salvo em: {caminho_incerteza}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de incerteza: {erro}")

def enviar_missao_robo_postura_SEM_EKF(
    ponto_robo,
    waypoints_formatados
):

    rvp.iniciar(PORTA_SERIAL, BAUD_RATE)

    try:
        rvp.set_new_pose(ponto_robo)
        rvp.estado()
        fusao.iniciar_historico(waypoints_formatados, ponto_robo, com_ekf=False)
        rvp.set_sample_callback(fusao.registrar_amostra_sem_ekf)
        rvp.set_convergence_callback(fusao.registrar_convergencia_waypoint)
        rvp.executar_trajetoria(waypoints_formatados, timeout_por_ponto=40.0)

    finally:
        rvp.set_sample_callback(None)
        rvp.set_convergence_callback(None)
        try:
            rvp.parar()
        finally:
            try:
                rvp.fechar()
            finally:
                caminho_historico = fusao.salvar_historico()
                print(f"Histórico salvo em: {caminho_historico}")
                try:
                    caminho_grafico = plotar_historico(caminho_historico)
                    print(f"Gráfico salvo em: {caminho_grafico}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico: {erro}")
                try:
                    caminho_distancias = plotar_distancias_camera(caminho_historico)
                    if caminho_distancias is None:
                        print("Gráfico de distâncias não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico de distâncias salvo em: {caminho_distancias}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de distâncias: {erro}")
                try:
                    caminho_pose_tempo = plotar_componentes_pose_tempo(caminho_historico)
                    if caminho_pose_tempo is None:
                        print("Gráfico temporal da pose não gerado: dados insuficientes.")
                    else:
                        print(f"Gráfico temporal da pose salvo em: {caminho_pose_tempo}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico temporal da pose: {erro}")
                try:
                    caminho_incerteza = plotar_incerteza_ekf(caminho_historico)
                    if caminho_incerteza is None:
                        print("Gráfico de incerteza não gerado: missão sem EKF ou sem covariância.")
                    else:
                        print(f"Gráfico de incerteza salvo em: {caminho_incerteza}")
                except Exception as erro:
                    print(f"Não foi possível gerar o gráfico de incerteza: {erro}")



def desenharResultados(frame, objetos: list[Objeto], calibracao: Calibracao):
    for obj in objetos:
        cx, cy = obj.centroide

        cv2.drawContours(frame, [obj.contorno], -1, (128, 128, 128), 1)
        cv2.drawContours(frame, [obj.poligono], -1, obj.cor, 3)
        cv2.circle(frame, (cx, cy), 4, obj.cor, -1)

        if obj.area >= 1000:
            x_m, y_m = calibracao.pixel_para_m(cx, cy, ORIGEM_PIXELS)
            rotulo = f"{obj.nome} ({x_m:.1f}, {y_m:.1f}) m"
        else:
            rotulo = f"{obj.nome} ({obj.vertices}v)"
        cv2.putText(
            frame,
            rotulo,
            (cx - 30, cy - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )

    return frame


def abrir_camera():
    try:
        video = cv2.VideoCapture(CAM_INDEX)
        if not video.isOpened():
            raise RuntimeError("câmera não abriu")
        ok, _ = video.read()
        if not ok:
            raise RuntimeError("câmera abriu mas não entregou frame")
        return video
    except Exception as e:
        print(f"Câmera indisponível ({e}); usando imagens estáticas.")
        return None


def aguardar_calibracao(video):
    while True:
        ok, frame = video.read()
        if not ok:
            print("Falha ao ler frame da câmera.")
            return None

        preview = frame.copy()
        cv2.putText(
            preview,
            "N = calibrar com este frame | Q = sair",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Aguardando calibracao", preview)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("n"), ord("N")):
            cv2.destroyWindow("Aguardando calibracao")
            return frame
        if tecla in (ord("q"), ord("Q")):
            return None


def processar_frame(frame_bruto, calibracao, caminho_real):
    frame = adicionar_borda_preta(frame_bruto)
    if frame is None:
        raise FileNotFoundError("Não foi possível abrir a imagem de processamento")

    centros_vermelhos, mascara_vermelha = detectarMarcadoresVermelhos(frame)
    centros_amarelos, _ = detectarMarcadoresAmarelos(frame)

    if centros_vermelhos:
        inicio_px = centros_vermelhos[0]
    else:
        inicio_px = calibracao.m_para_pixel(*INICIO_M, ORIGEM_PIXELS)

    if centros_amarelos:
        referencia_angulo_px = centros_amarelos[0]
    else:
        referencia_angulo_px = calibracao.m_para_pixel(*INICIO_M, ORIGEM_PIXELS)

    objetivo_px = calibracao.m_para_pixel(*OBJETIVO_M, ORIGEM_PIXELS)


    objetos, mascara, arena, circulo = detectarFormas(frame, mascara_vermelha, inicio_px, calibracao.m_para_pixels_inteiro(RAIO_ROBO_M))

    altura, largura = frame.shape[:2]
    limites = (0, 0, largura - 1, altura - 1)
    raio_robo_px = RAIO_ROBO_M * calibracao.pixels_por_m

    proibido = construir_obstaculos_dilatados(mascara, arena, raio_robo_px)
    obstaculos_para_sites = extrair_contornos_sites(proibido)

    bordas = build_voronoi_roadmap(obstaculos_para_sites, limites, proibido)

    for a, b in bordas:
        p1 = tuple(np.round(a).astype(int))
        p2 = tuple(np.round(b).astype(int))
        cv2.line(frame, p1, p2, (0, 255, 0), 2)

    contornos_proibido, _ = cv2.findContours(
        proibido, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(frame, contornos_proibido, -1, (255, 0, 255), 1)

    arestas_inicio = conectar_ao_roadmap(inicio_px, bordas, proibido)
    arestas_objetivo = conectar_ao_roadmap(objetivo_px, bordas, proibido)

    bordas_busca = bordas + arestas_inicio + arestas_objetivo

    caminho_px = dijkstra_on_edges(bordas_busca, inicio_px, objetivo_px)

    # nenhum caminho encontrado
    if caminho_px is None or len(caminho_px) < 2:
        caminho_m = np.empty((0, 2))
        waypoints_formatados = []
    else:
        caminho_px = simplificar_caminho(np.array(caminho_px), max_pontos=7)
        
        caminho_m = np.array(
            [calibracao.pixel_para_m(x, y, ORIGEM_PIXELS) for x, y in caminho_px],
            dtype=float,
        ).reshape(-1, 2)

        waypoints_formatados = formatar_waypoints(caminho_m)


        for p, q in zip(caminho_px[:-1], caminho_px[1:]):
            cv2.line(
                frame,
                tuple(np.round(p).astype(int)),
                tuple(np.round(q).astype(int)),
                (0, 0, 255),
                3,
            )

        # desenhar_setas_waypoints(frame, caminho_px, waypoints_formatados, calibracao)

    # marcacao do centro vermelho
    x_px, y_px = inicio_px
    x_red_m, y_red_m = calibracao.pixel_para_m(x_px, y_px, ORIGEM_PIXELS)
    
    

    centro_px = (int(round(x_px)), int(round(y_px)))
    cv2.circle(frame, centro_px, 6, (0, 0, 255), -1)
    cv2.putText(
        frame,
        f"({x_red_m:.2f}, {y_red_m:.2f}) m",
        (centro_px[0] + 10, centro_px[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
    )

    # destino
    x_px, y_px = objetivo_px
    x_m, y_m = calibracao.pixel_para_m(x_px, y_px, ORIGEM_PIXELS)
    centro_px = (int(round(x_px)), int(round(y_px)))
    cv2.circle(frame, centro_px, 6, (255, 0, 0), -1)
    cv2.putText(
        frame,
        f"({x_m:.2f}, {y_m:.2f}) m",
        (centro_px[0] + 10, centro_px[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
    )


    x_px, y_px = referencia_angulo_px
    x_yel_m, y_yel_m = calibracao.pixel_para_m(x_px, y_px, ORIGEM_PIXELS)

    centro_px = (int(round(x_px)), int(round(y_px)))
    cv2.circle(frame, centro_px, 6, (255, 230, 40), -1)
    cv2.putText(
        frame,
        f"({x_yel_m:.2f}, {y_yel_m:.2f}) m",
        (centro_px[0] + 10, centro_px[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 230, 40),
        2,
    )

    # print("val",y_yel_m-y_red_m,x_yel_m-x_red_m)
    delta_x = x_red_m - x_yel_m
    delta_y = y_yel_m - y_red_m
    theta_rad = math.atan2(delta_x, delta_y)
    theta = math.degrees(theta_rad)

    if centros_vermelhos:
        fusao.atualizar_camera(x_red_m, y_red_m, theta_rad)


    # waypoints_formatados = [(0,0,0), (0.5, 0, 0),(1.0, 0, 0)]
    # print("ANGULO:", theta_rad, theta)

    tecla = cv2.waitKey(1) & 0xFF
    real_path = None
    if tecla in (ord("s"), ord("S")):
        real_path = caminho_px
        print(waypoints_formatados[1:])
        t = threading.Thread(
            target=enviar_missao_robo, 
            args=([x_red_m, y_red_m, theta], waypoints_formatados[1:]), 
            daemon=True
        )
        t.start()
        print("START_POSICAO")

    elif tecla in (ord('w'), ord('W')):
        real_path = caminho_px
        t = threading.Thread(
            target=enviar_missao_robo_postura, 
            args=([x_red_m, y_red_m, theta], waypoints_formatados[1:]), 
            daemon=True
        )
        t.start()
        print("START_POSTURA")

    elif tecla in (ord("g"), ord("G")):
        real_path = caminho_px
        print(waypoints_formatados[1:])
        t = threading.Thread(
            target=enviar_missao_robo_SEM_EKF, 
            args=([x_red_m, y_red_m, theta], waypoints_formatados[1:]), 
            daemon=True
        )
        t.start()
        print("START_POSICAO (SEM EKF)")

    elif tecla in (ord('t'), ord('T')):
        real_path = caminho_px
        t = threading.Thread(
            target=enviar_missao_robo_postura_SEM_EKF, 
            args=([x_red_m, y_red_m, theta], waypoints_formatados[1:]), 
            daemon=True
        )
        t.start()
        print("START_POSTURA (SEM EKF)")

    desenhar_referencial(frame, calibracao, ORIGEM_PIXELS)
    frame = desenharResultados(frame, objetos, calibracao)

    return frame, mascara, proibido, circulo, real_path


def main():
    video = abrir_camera()

    # caso não tenha camera
    if video is None:
        imagem_calib = cv2.imread(str(IMAGEM_CALIBRACAO), cv2.IMREAD_GRAYSCALE)
        if imagem_calib is None:
            raise FileNotFoundError(
                f"Não foi possível abrir a imagem de calibração: {IMAGEM_CALIBRACAO}"
            )
        if imagem_calib.ndim == 3:
            imagem_calib = cv2.cvtColor(imagem_calib, cv2.COLOR_BGR2GRAY)

        calibracao = calibrar_xadrez(
            adicionar_borda_preta(imagem_calib), LADO_QUADRADO_M
        )

        frame_bruto = cv2.imread(IMAGEM_PROCESSAMENTO)
        if frame_bruto is None:
            raise FileNotFoundError(
                f"Não foi possível abrir a imagem: {IMAGEM_PROCESSAMENTO}"
            )
        
        frame, mascara, proibido, circulo, caminho = processar_frame(frame_bruto, calibracao, None)

        cv2.imshow("mascara obstaculos", mascara)
        cv2.imshow("regiao proibida", proibido)
        cv2.imshow("Exclusao robô", circulo)
        cv2.imshow("Mapeamento pixel para m", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return


    try:
        # frame_calib = aguardar_calibracao(video)
        # if frame_calib is None:
        #     return
        # if frame_calib.ndim == 3:
        #     frame_calib = cv2.cvtColor(frame_calib, cv2.COLOR_BGR2GRAY)

        # calibracao = calibrar_xadrez(
        #     adicionar_borda_preta(frame_calib), LADO_QUADRADO_M
        # )
        imagem_calib = cv2.imread(str(IMAGEM_CALIBRACAO), cv2.IMREAD_GRAYSCALE)
        if imagem_calib is None:
            raise FileNotFoundError(
                f"Não foi possível abrir a imagem de calibração: {IMAGEM_CALIBRACAO}"
            )
        if imagem_calib.ndim == 3:
            imagem_calib = cv2.cvtColor(imagem_calib, cv2.COLOR_BGR2GRAY)

        calibracao = calibrar_xadrez(
            adicionar_borda_preta(imagem_calib), LADO_QUADRADO_M
        )

        print(
            f"Calibração: {calibracao.pixels_por_m:.2f} px/m; "
            f"ângulo dos eixos: {np.degrees(calibracao.angulo_rad):.2f}°; "
            f"quadrados detectados: {calibracao.quadrados_detectados}"
        )

        caminho_salvo = None
        caminho = []

        while True:
            ok, frame_bruto = video.read()
            if not ok:
                print("Falha ao ler frame; encerrando.")
                break

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q")):
                break

            frame, mascara, proibido, circulo, caminho = processar_frame(frame_bruto, calibracao, caminho_salvo)


            if caminho is not None and len(caminho) >= 2:
                caminho_salvo = caminho


            if caminho_salvo is not None and len(caminho_salvo) >= 1:
                for p in caminho_salvo:
                    cv2.circle(
                        frame,
                        tuple(np.round(p).astype(int)),
                        radius=5,
                        color=(0, 133, 242),
                        thickness=-1,
                    )

            cv2.imshow("mascara obstaculos", mascara)
            cv2.imshow("regiao proibida", proibido)
            cv2.imshow("Exclusao robô", circulo)
            cv2.imshow("Mapeamento pixel para m", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    # wp = [(0.5, 0, 0),(1.0, 0, 0)]
    #wp = [(0.2, 0, 0), (0.3, 0, 0), (0.4, 0, 0)]
    # enviar_missao_robo_SEM_EKF((0,0,0), wp)