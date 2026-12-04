from kalman import EKFCamera
import math
import threading


class FusaoPose:
    """Liga a câmera (thread principal) ao controle (thread da missão)."""
    GATE_M = 0.25   # descarta medidas da câmera que "pulam" mais que isso

    def __init__(self):
        self.lock = threading.Lock()
        self.ekf = EKFCamera(
            alpha=[0.05, 0.01, 0.01, 0.05],
            sigma_x=0.015, sigma_y=0.015,
            sigma_theta=None,      # câmera só dá (x, y), sem orientação
            degrees=False,
        )
        self._z = None

    def iniciar(self, x, y, theta_rad):
        with self.lock:
            self.ekf.reset(x, y, theta_rad)
            self._z = None

    def atualizar_camera(self, x, y):
        """Chamada pela thread da câmera a cada detecção REAL do marcador."""
        with self.lock:
            if self.ekf.mu is None:
                return
            if math.hypot(x - self.ekf.mu[0], y - self.ekf.mu[1]) > self.GATE_M:
                return
            self._z = (x, y)

    def pose(self, v, w):
        """Chamada pelo controle: predição com (v, w) + correção se houver medida nova."""
        with self.lock:
            z, self._z = self._z, None     # consome: cada medida é usada uma vez só
            self.ekf.step(u=(v, w), z=z)
            p = self.ekf.pose
        return p["x"], p["y"], p["th_rad"]

