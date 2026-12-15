"""EKF para robô diferencial observado por uma câmera fixa no teto.

Segue as equações do artigo "An Introduction to the Kalman Filter"
(Welch & Bishop, TR 95-041), seção 2 (Extended Kalman Filter).

Estado        : x̂ = [x, y, theta]   (metros, metros, RADIANOS)
Controle      : u  = (vel, omega)    (m/s, rad/s)
Medida        : z  = [x, y, theta] ou [x, y]  (theta em graus se degrees=True)

Correspondência artigo -> código
---------------------------------------------------------------------------
 x̂_k, P_k           self.mu, self.Sigma
 f(x, u, w)  (2.1)   self.f()  -> x' = x + (vel + w1) cos(th) dt
                                  y' = y + (vel + w1) sin(th) dt
                                  th' = th + (omega + w2) dt
                     (w = [w1, w2] é o ruído de processo, ENTRA NOS CONTROLES)
 A_k                 df/dx   avaliado em (x̂_k, u_k, 0)   -> 3x3
 W_k                 df/dw   avaliado em (x̂_k, u_k, 0)   -> 3x2
 Q_k                 covariância de w                     -> 2x2
 h(x, v)     (2.2)   H x + v   (a câmera mede a pose direto)
 H_k                 dh/dx                                -> m x 3
 V_k                 dh/dv  = I                           -> m x m
 R_k                 covariância de v                     -> m x m

Time update (predição)
    (2.14)  x̂⁻_{k+1} = f(x̂_k, u_k, 0)
    (2.15)  P⁻_{k+1} = A P_k Aᵀ + W Q Wᵀ
Measurement update (correção)
    (2.16)  K_k = P⁻ Hᵀ (H P⁻ Hᵀ + V R Vᵀ)⁻¹
    (2.17)  x̂_k = x̂⁻ + K (z - h(x̂⁻, 0))
    (2.18)  P_k = (I - K H) P⁻

Obs.: no artigo "v" é o ruído de medida; aqui a velocidade linear se chama
`vel` para não confundir.

Uso típico:
    ekf = EKFCamera(alpha=[0.05, 0.01, 0.01, 0.05],
                    sigma_x=0.02, sigma_y=0.02, sigma_theta=np.deg2rad(3))

    pose = ekf.step(u=(vel, omega), z=[x_cam, y_cam, th_cam_deg], dt=0.05)
    pose = ekf.step(u=(vel, omega), z=None, dt=0.05)   # frame sem detecção
    print(pose["x"], pose["y"], pose["th_deg"])
"""
import time
import numpy as np


def wrap_angle(a):
    """Normaliza um ângulo para [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class EKFCamera:
    def __init__(self, alpha, sigma_x, sigma_y, sigma_theta=None,
                 degrees=True, homography=None, q_min=1e-6):
        """
        alpha       : (a1, a2, a3, a4) -> Q_k = diag(a1*vel² + a2*omega²,
                                                      a3*vel² + a4*omega²)
        sigma_x/y   : ruído da câmera em metros (> 0)
        sigma_theta : ruído do ângulo da câmera em RADIANOS (> 0);
                      None se a câmera só fornece (x, y)
        degrees     : True se o theta que vem da câmera está em graus
        homography  : matriz 3x3 pixel -> metros (opcional, só para
                      pixel_to_world())
        q_min       : piso somado à diagonal de Q para o filtro não ficar
                      100% confiante quando o robô está parado (o artigo
                      usa Q pequeno mas não-nulo, ex.: 1e-5)
        """
        self.alpha = np.asarray(alpha, dtype=float)
        self.q_min = float(q_min)
        self.degrees = degrees
        self.homography = (None if homography is None
                           else np.asarray(homography, float))

        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.configure_heading_measurement(sigma_theta)

        self.mu = None            # x̂ (None até inicializar)
        self.Sigma = None         # P


        self.mu_pred = None
        self.Sigma_pred = None  


        self.likelihood = 1.0     # p(z) da última correção
        self._t_last = None

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def reset(self, x, y, theta, P0=None):
        """Inicializa o estado. theta em graus se degrees=True, senão rad."""
        th = np.deg2rad(theta) if self.degrees else theta
        self.mu = np.array([x, y, wrap_angle(th)], dtype=float)

        # incerteza inicial: 5 cm em x e y, 5 graus em theta
        self.Sigma = (np.diag([0.05**2, 0.05**2, np.deg2rad(5)**2])
                      if P0 is None else np.asarray(P0, dtype=float))
        self.mu_pred = None
        self.Sigma_pred = None
        self._t_last = None

    def configure_heading_measurement(self, sigma_theta=None):
        """Configura a correção da câmera para posição ou pose completa."""
        self.use_heading = sigma_theta is not None
        self.H = np.eye(3) if self.use_heading else np.eye(3)[:2]
        self.V = np.eye(self.H.shape[0])
        variancias = [self.sigma_x**2, self.sigma_y**2]
        if self.use_heading:
            variancias.append(sigma_theta**2)
        self.R = np.diag(variancias)

    @property
    def pose(self):
        x, y, th = self.mu
        return {"x": float(x), "y": float(y),
                "th_rad": float(th), "th_deg": float(np.degrees(th))}

    def pixel_to_world(self, px, py):
        """Converte pixel -> metros usando a homografia informada."""
        if self.homography is None:
            raise ValueError("Passe 'homography' no construtor para usar isto.")
        p = self.homography @ np.array([px, py, 1.0])
        return p[0] / p[2], p[1] / p[2]

    def _parse_z(self, z):
        z = np.asarray(z, dtype=float).reshape(-1)
        if self.use_heading:
            if z.size != 3:
                raise ValueError("A medida deve conter x, y e theta.")
            if self.degrees:
                z[2] = np.deg2rad(z[2])
            z[2] = wrap_angle(z[2])
        else:
            if z.size not in (2, 3):
                raise ValueError("A medida deve conter x e y, com theta opcional.")
            z = z[:2]
        return z

    # ------------------------------------------------------------------
    # Modelo de processo f(x, u, 0)  -- movimento em linha reta por passo
    # ------------------------------------------------------------------
    @staticmethod
    def f(x, u, dt):
        vel, omega = u
        th = x[2]
        return np.array([x[0] + vel * np.cos(th) * dt,
                         x[1] + vel * np.sin(th) * dt,
                         wrap_angle(th + omega * dt)])

    # ------------------------------------------------------------------
    # TIME UPDATE (2.14) e (2.15)
    # ------------------------------------------------------------------
    def predict(self, u, dt):
        vel, omega = u
        th = self.mu[2]
        s, c = np.sin(th), np.cos(th)
        a1, a2, a3, a4 = self.alpha

        # A = df/dx em (x̂, u, 0)
        A = np.array([
            [1.0, 0.0, -vel * dt * s],
            [0.0, 1.0,  vel * dt * c],
            [0.0, 0.0,  1.0],
        ])

        # W = df/dw em (x̂, u, 0)   (w = ruído somado a vel e omega)
        W = np.array([
            [c * dt, 0.0],
            [s * dt, 0.0],
            [0.0,    dt],
        ])

        # Q = cov(w)  (ruído proporcional ao controle + piso)
        Q = np.diag([a1 * vel**2 + a2 * omega**2 + self.q_min,
                     a3 * vel**2 + a4 * omega**2 + self.q_min])

        # (2.14) e (2.15)
        self.mu = self.f(self.mu, u, dt)
        self.Sigma = A @ self.Sigma @ A.T + W @ Q @ W.T

        self.mu_pred = self.mu.copy()
        self.Sigma_pred = self.Sigma.copy()

    # ------------------------------------------------------------------
    # MEASUREMENT UPDATE (2.16), (2.17) e (2.18)
    # ------------------------------------------------------------------
    def correct(self, z):
        H, V, R = self.H, self.V, self.R
        z = self._parse_z(z)

        # resíduo: z - h(x̂⁻, 0)
        innov = z - H @ self.mu
        if self.use_heading:
            innov[2] = wrap_angle(innov[2])

        # (2.16)  K = P⁻ Hᵀ (H P⁻ Hᵀ + V R Vᵀ)⁻¹
        S = H @ self.Sigma @ H.T + V @ R @ V.T
        S_inv = np.linalg.inv(S)
        K = self.Sigma @ H.T @ S_inv

        # (2.17)
        mu = self.mu + K @ innov
        mu[2] = wrap_angle(mu[2])
        self.mu = mu

        # (2.18)  (+ simetrização para evitar deriva numérica)
        P = (np.eye(3) - K @ H) @ self.Sigma
        self.Sigma = 0.5 * (P + P.T)

        self.likelihood = (np.linalg.det(2 * np.pi * S) ** -0.5
                           * np.exp(-0.5 * innov @ S_inv @ innov))

    # ------------------------------------------------------------------
    # Um ciclo completo: predição + correção (se houver medida)
    # ------------------------------------------------------------------
    def step(self, u, z=None, dt=None):
        """
        u  : (vel, omega)
        z  : medida da câmera ou None (frame sem detecção)
        dt : segundos desde o último step; se None, mede com o relógio
        Retorna a pose estimada (dict) ou None se ainda não inicializou.
        """
        now = time.perf_counter()
        if dt is None:
            dt = 0.0 if self._t_last is None else now - self._t_last
        self._t_last = now

        # primeira medida inicializa o filtro
        if self.mu is None:
            if z is None:
                return None
            z = np.asarray(z, dtype=float)
            self.reset(z[0], z[1], z[2] if self.use_heading else 0.0)
            return self.pose

        self.predict(u, dt)

        if z is not None:
            self.correct(z)
        else:
            self.likelihood = 1.0
        return self.pose