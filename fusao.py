from kalman import EKFCamera
import math
import json
import threading
import time
import numpy as np
from pathlib import Path


class FusaoPose:
    """Liga a câmera (thread principal) ao controle (thread da missão)."""
    GATE_M = 0.25

    def __init__(self):
        self.lock = threading.Lock()
        self.ekf = EKFCamera(
            alpha=[0.05, 0.02, 0.02, 0.05],
            sigma_x=0.015, sigma_y=0.015,
            sigma_theta=np.deg2rad(1),
            degrees=False,
        )
        self._z = None
        self._camera_latest = None
        self._ultima_odometria = None
        self._historico_com_ekf = True
        self.historico = {
            "modo": "ekf",
            "inicio": None,
            "waypoints": [],
            "medidas_camera": [],
            "amostras": [],
            "convergencias_waypoints": [],
        }

    def iniciar_historico(self, waypoints, inicio=None, com_ekf=True):
        """Inicia o histórico da missão com a posição inicial e a rota."""
        with self.lock:
            self.historico = {
                "modo": "ekf" if com_ekf else "sem_ekf",
                "inicio": (
                    None if inicio is None else {
                        "x_m": float(inicio[0]),
                        "y_m": float(inicio[1]),
                    }
                ),
                "waypoints": [[float(valor) for valor in ponto] for ponto in waypoints],
                "medidas_camera": [],
                "amostras": [],
                "convergencias_waypoints": [],
            }
            self._historico_com_ekf = com_ekf
            self._camera_latest = None
            self._ultima_odometria = None

    def salvar_historico(self, caminho=None):
        """Salva uma cópia consistente do histórico em JSON."""
        if caminho is None:
            nome = time.strftime("historico_trajetoria_%Y%m%d_%H%M%S.json")
            caminho = Path(nome)
        else:
            caminho = Path(caminho)

        with self.lock:
            conteudo = json.dumps(self.historico, ensure_ascii=False, indent=2)

        caminho.write_text(conteudo, encoding="utf-8")
        return caminho

    def iniciar(self, x, y, theta_rad, sigma_theta):
        ekf=self.ekf
        if sigma_theta is not None:
            ekf.R = np.diag([ekf.sigma_x**2, ekf.sigma_y**2, sigma_theta**2])
        else:
            ekf.R = np.diag([ekf.sigma_x**2, ekf.sigma_y**2])
            
        with self.lock:
            self.ekf.reset(x, y, theta_rad)
            self._z = None

    def atualizar_camera(self, x, y, theta_rad):
        """
        Recebe uma nova medida completa da câmera:
        x, y em metros e theta em radianos.
        """
        with self.lock:
            timestamp = time.perf_counter()
            self._camera_latest = {
                "timestamp_monotonic_s": timestamp,
                "x_m": float(x),
                "y_m": float(y),
                "theta_rad": float(theta_rad),
                "passou_gate_ekf": None if not self._historico_com_ekf else False,
            }
            self.historico["medidas_camera"].append(self._camera_latest.copy())

            if not self._historico_com_ekf:
                return

            if self.ekf.mu is None:
                return

            # Gate de posição: rejeita detecções muito distantes
            distancia = math.hypot(
                x - self.ekf.mu[0],
                y - self.ekf.mu[1]
            )

            if distancia > self.GATE_M:
                return

            self._camera_latest["passou_gate_ekf"] = True
            self.historico["medidas_camera"][-1]["passou_gate_ekf"] = True
            self._z = (
                float(x),
                float(y),
                float(theta_rad)
            )

    def pose(self, v, w, odometria=None):
        """Chamada pelo controle: predição com (v, w) + correção se houver medida nova."""
        with self.lock:
            z, self._z = self._z, None
            self.ekf.step(u=(v, w), z=z)
            p = self.ekf.pose
            self._ultima_odometria = (
                None if odometria is None else {
                    "x_m": float(odometria["x"]),
                    "y_m": float(odometria["y"]),
                    "theta_deg": float(odometria["th"]),
                }
            )

            mu_pred = self.ekf.mu_pred
            sigma_pred = self.ekf.Sigma_pred
            amostra = {
                "timestamp_monotonic_s": time.perf_counter(),
                "ekf_predito": (
                    None if mu_pred is None else {
                        "x_m": float(mu_pred[0]),
                        "y_m": float(mu_pred[1]),
                        "theta_rad": float(mu_pred[2]),
                    }
                ),
                "ekf_estimado": {
                    "x_m": p["x"],
                    "y_m": p["y"],
                    "theta_rad": p["th_rad"],
                },
                "odometria": (
                    None if self._ultima_odometria is None
                    else self._ultima_odometria.copy()
                ),
                "P_predito": (
                    None if sigma_pred is None else sigma_pred.copy().tolist()
                ),
                "P_estimado": self.ekf.Sigma.copy().tolist(),
            }
            self.historico["amostras"].append(amostra)
        return p["x"], p["y"], p["th_rad"]

    def registrar_amostra_sem_ekf(self, odometria):
        """Registra a odometria em cada iteração de uma missão sem EKF."""
        with self.lock:
            odom = {
                "x_m": float(odometria["x"]),
                "y_m": float(odometria["y"]),
                "theta_deg": float(odometria["th"]),
            }
            self._ultima_odometria = odom
            self.historico["amostras"].append({
                "timestamp_monotonic_s": time.perf_counter(),
                "ekf_predito": None,
                "ekf_estimado": None,
                "odometria": odom.copy(),
                "P_predito": None,
                "P_estimado": None,
            })

    def registrar_convergencia_waypoint(self, indice, alvo):
        """Registra estados sincronizados no ciclo em que o controle converge."""
        with self.lock:
            pose = self.ekf.pose if self._historico_com_ekf else None
            mu_pred = self.ekf.mu_pred if self._historico_com_ekf else None
            self.historico["convergencias_waypoints"].append({
                "timestamp_monotonic_s": time.perf_counter(),
                "indice_waypoint": indice,
                "alvo": dict(alvo),
                "camera_ponto_vermelho": (
                    None if self._camera_latest is None
                    else self._camera_latest.copy()
                ),
                "ekf_predito": (
                    None if mu_pred is None else {
                        "x_m": float(mu_pred[0]),
                        "y_m": float(mu_pred[1]),
                        "theta_rad": float(mu_pred[2]),
                    }
                ),
                "ekf_estimado": {
                    "x_m": pose["x"],
                    "y_m": pose["y"],
                    "theta_rad": pose["th_rad"],
                } if pose is not None else None,
                "odometria": (
                    None if self._ultima_odometria is None
                    else self._ultima_odometria.copy()
                ),
            })

