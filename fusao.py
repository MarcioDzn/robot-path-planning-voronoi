from kalman import EKFCamera
import math
import threading
import numpy as np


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
            if self.ekf.mu is None:
                return

            # Gate de posição: rejeita detecções muito distantes
            distancia = math.hypot(
                x - self.ekf.mu[0],
                y - self.ekf.mu[1]
            )

            if distancia > self.GATE_M:
                return

            self._z = (
                float(x),
                float(y),
                float(theta_rad)
            )

    def pose(self, v, w):
        """Chamada pelo controle: predição com (v, w) + correção se houver medida nova."""
        with self.lock:
            z, self._z = self._z, None
            self.ekf.step(u=(v, w), z=z)
            p = self.ekf.pose
        return p["x"], p["y"], p["th_rad"]

