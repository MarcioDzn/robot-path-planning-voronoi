import cv2
import numpy as np
from aux_class import Objeto


MIN_AREA = 1000
EPSILON_FACTOR = 0.002
LIMITE_PRETO = 70
RAIO_IGNORAR = 80


def classificarForma(cnt, approx):
    vertices = len(approx)

    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)

    circ = (4 * np.pi * area) / (peri ** 2) if peri > 0 else 0

    if vertices >= 8 and circ > 0.85:
        return "Circulo", (0, 255, 255)

    elif vertices == 3:
        return "Triangulo", (255, 0, 0)

    elif vertices == 4:
        (_, _), (w, h), _ = cv2.minAreaRect(approx)
        prop = w / h if h > 0 else 0

        if 0.95 <= prop <= 1.05:
            return "Quadrado", (0, 255, 0)
        else:
            return "Retangulo", (0, 165, 255)

    elif vertices == 5:
        return "Pentagono", (255, 0, 255)

    elif vertices == 6:
        return "Hexagono", (0, 0, 255)

    elif vertices == 7:
        return "Heptagono", (128, 0, 128)

    elif vertices == 8:
        return "Octogono", (255, 255, 0)

    else:
        return f"Poligono ({vertices})", (128, 128, 128)


def detectarMarcadoresVermelhos(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mascara_vermelha = cv2.inRange(
        hsv,
        np.array([0, 200, 50]),
        np.array([20, 255, 255]),
    )
    mascara_vermelha = cv2.bitwise_or(
        mascara_vermelha,
        cv2.inRange(
            hsv,
            np.array([160, 60, 50]),
            np.array([180, 255, 255]),
        ),
    )

    kernel = np.ones((3, 3), np.uint8)
    mascara_vermelha = cv2.morphologyEx(
        mascara_vermelha,
        cv2.MORPH_OPEN,
        kernel,
    )
    mascara_vermelha = cv2.morphologyEx(
        mascara_vermelha,
        cv2.MORPH_CLOSE,
        kernel,
    )

    contornos_vermelhos, _ = cv2.findContours(
        mascara_vermelha,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    centros = []
    mascara_marcadores = np.zeros_like(mascara_vermelha)
    for contorno in contornos_vermelhos:
        area = cv2.contourArea(contorno)
        if area < 100:
            continue

        momentos = cv2.moments(contorno)
        if momentos["m00"] == 0:
            continue

        centro = (
            int(round(momentos["m10"] / momentos["m00"])),
            int(round(momentos["m01"] / momentos["m00"])),
        )

        centros.append(centro)
        cv2.drawContours(
            mascara_marcadores,
            [contorno],
            -1,
            255,
            cv2.FILLED,
        )

    return centros, mascara_marcadores

def detectarMarcadoresAmarelos(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mascara_amarelo = cv2.inRange(
        hsv,
        np.array([20, 100, 100]),
        np.array([35, 255, 255]),
    )

    kernel = np.ones((3, 3), np.uint8)
    mascara_amarelo = cv2.morphologyEx(
        mascara_amarelo,
        cv2.MORPH_OPEN,
        kernel,
    )
    mascara_amarelo = cv2.morphologyEx(
        mascara_amarelo,
        cv2.MORPH_CLOSE,
        kernel,
    )

    contornos_amarelos, _ = cv2.findContours(
        mascara_amarelo,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    centros = []
    mascara_marcadores = np.zeros_like(mascara_amarelo)
    for contorno in contornos_amarelos:
        area = cv2.contourArea(contorno)
        if area < 100:
            continue

        momentos = cv2.moments(contorno)
        if momentos["m00"] == 0:
            continue

        centro = (
            int(round(momentos["m10"] / momentos["m00"])),
            int(round(momentos["m01"] / momentos["m00"])),
        )

        centros.append(centro)
        cv2.drawContours(
            mascara_marcadores,
            [contorno],
            -1,
            255,
            cv2.FILLED,
        )

    return centros, mascara_marcadores


def detectarFormas(frame, mascara_exclusao=None, ponto_central=None, raio_metros=0):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # identifica a regiao branca da arena
    _, mascara_arena = cv2.threshold(
        blur, LIMITE_PRETO, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((5, 5), np.uint8)

    mascara_arena = cv2.morphologyEx(
        mascara_arena, cv2.MORPH_CLOSE, kernel
    )

    # encontra as regiões brancas
    contornos_arena, _ = cv2.findContours(
        mascara_arena,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contornos_arena:
        return [], np.zeros_like(gray), np.zeros_like(gray)

    # a maior região branca é considerada a arena
    contorno_arena = max(
        contornos_arena, key=cv2.contourArea
    )

    mascara_arena = np.zeros_like(gray)

    cv2.drawContours(
        mascara_arena,
        [contorno_arena],
        -1,
        255,
        cv2.FILLED
    )

    
    # detecta objetos pretos
    _, mascara_pretos = cv2.threshold(
        blur, LIMITE_PRETO, 255, cv2.THRESH_BINARY_INV
    )

    mascara_obstaculos = cv2.bitwise_and(
        mascara_pretos, mascara_arena
    )

    # remove ruídos pequenos
    kernel_ruido = np.ones((3, 3), np.uint8)

    mascara_obstaculos = cv2.morphologyEx(
        mascara_obstaculos, cv2.MORPH_OPEN, kernel_ruido
    )

    mascara_obstaculos = cv2.morphologyEx(
        mascara_obstaculos, cv2.MORPH_CLOSE, kernel_ruido
    )
    if mascara_exclusao is not None:
        mascara_obstaculos = cv2.bitwise_and(
            mascara_obstaculos, cv2.bitwise_not(mascara_exclusao)
        )

    circulo = np.zeros_like(mascara_obstaculos)
    centro = (int(round(ponto_central[0])), int(round(ponto_central[1])))
    cv2.circle(circulo, centro, int(round(raio_metros*1.7)), 255, thickness=-1)

    mascara_obstaculos = cv2.bitwise_and(
        mascara_obstaculos, cv2.bitwise_not(circulo)
    )

    # extrai e classifica obstaculos
    contours, _ = cv2.findContours(
        mascara_obstaculos,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    objetos = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area < MIN_AREA:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(
            cnt, EPSILON_FACTOR * peri, True
        )

        if len(approx) < 3:
            continue

        nome, cor = classificarForma(cnt, approx)

        M = cv2.moments(cnt)

        if M["m00"] == 0:
            continue

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        obj = Objeto(
            nome, [cx, cy], cnt, approx,
            len(approx), area, cor
        )

        objetos.append(obj)
    
    
    return objetos, mascara_obstaculos, mascara_arena, circulo