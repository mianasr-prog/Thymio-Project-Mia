import math
import numpy as np


def wrap_angle(angle: float) -> float:
    """
    Ramène un angle dans [-pi, pi].
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class LocalizationFilter:
    """
    EKF 2D pour Thymio :
    - état x = [x, y, theta]
    - entrées = vL, vR (mm/s)
    - mesure = position caméra (x, y, theta) si dispo
    """

    def __init__(self, axle_length: float, x0: float, y0: float, theta0: float):
        # Géométrie du robot
        self.axle_length = float(axle_length)

        # État initial [x, y, theta]
        self.x = np.array([float(x0), float(y0), float(theta0)], dtype=float)

        # Covariance initiale (incertitudes sur x,y,theta)
        # Tu peux ajuster ces valeurs si tu veux plus/moins de confiance
        sigma_x0 = 50.0      # mm
        sigma_y0 = 50.0      # mm
        sigma_th0 = math.radians(10.0)  # rad

        self.P = np.diag([sigma_x0**2, sigma_y0**2, sigma_th0**2])

        # Bruit de modèle (encodeurs) – à TUNER si besoin
        # Q sera mis à l'échelle par dt^2 à chaque prédiction
        self.q_xy = 5.0      # mm d'incertitude / pas
        self.q_theta = math.radians(3.0)  # rad d'incertitude / pas

        # Bruit de mesure caméra R (en absolu, pas dépendant de dt)
        self.r_xy = 20.0      # mm d'incertitude sur mesure (x,y)
        self.r_theta = math.radians(5.0)  # rad

        # Seuils pour détecter une mesure aberrante / kidnapping
        self.dist_gate = 350.0          # mm
        self.angle_gate = math.radians(60.0)  # rad

    # ---------------------------------------------------------
    #   PREDICTION (encoders only)
    # ---------------------------------------------------------
    def _predict(self, vL: float, vR: float, dt: float):
        """
        Étape de prédiction du filtre :
        - intègre l'odométrie différentielle
        - propage la covariance avec le Jacobien F
        """
        dt = float(dt)
        if dt <= 0.0:
            return

        # État courant
        x, y, theta = self.x

        # Vitesses linéaires et angulaire
        v = 0.5 * (vL + vR)           # mm/s
        omega = (vR - vL) / self.axle_length  # rad/s

        # Modèle simple Euler explicite
        x_pred = x + v * math.cos(theta) * dt
        y_pred = y + v * math.sin(theta) * dt
        theta_pred = wrap_angle(theta + omega * dt)

        self.x = np.array([x_pred, y_pred, theta_pred], dtype=float)

        # Jacobien F = d f(x,u)/d x
        F = np.eye(3)
        F[0, 2] = -v * math.sin(theta) * dt
        F[1, 2] =  v * math.cos(theta) * dt

        # Bruit de modèle Q (scalé par dt^2)
        Q = np.diag([
            (self.q_xy * dt)**2,
            (self.q_xy * dt)**2,
            (self.q_theta * dt)**2
        ])

        # Propagation de la covariance
        self.P = F @ self.P @ F.T + Q

    # ---------------------------------------------------------
    #   UPDATE (vision, si dispo)
    # ---------------------------------------------------------
    def _update_with_camera(self, camera_pose):
        """
        Mise à jour EKF avec la pose caméra (x, y, theta).
        camera_pose = (x_cam, y_cam, theta_cam) avec theta_cam en radians.
        """
        if camera_pose is None:
            # Pas de caméra → pas d'update
            return

        z = np.array(camera_pose, dtype=float)
        z[2] = wrap_angle(z[2])

        x_pred = self.x.copy()

        # --- Gating / détection kidnapping ---
        dx = z[0] - x_pred[0]
        dy = z[1] - x_pred[1]
        dist = math.hypot(dx, dy)
        angle_err = wrap_angle(z[2] - x_pred[2])

        # Si la caméra dit quelque chose de TROP loin → on considère que le robot a été déplacé
        if dist > self.dist_gate or abs(angle_err) > self.angle_gate:
            print(
                f"[EKF] Kidnapping détecté par caméra "
                f"(dist={dist:.1f} mm, dθ={math.degrees(angle_err):.1f}°) → re-init sur caméra"
            )
            # On “reset” l'état sur la mesure caméra
            self.x = z
            self.P = np.diag([self.r_xy**2, self.r_xy**2, self.r_theta**2])
            return

        # --- Mise à jour standard EKF ---
        # Matrice de mesure H (on mesure directement x, y, theta)
        H = np.eye(3)
        R = np.diag([self.r_xy**2, self.r_xy**2, self.r_theta**2])

        # Innovation
        y = z - H @ self.x
        y[2] = wrap_angle(y[2])  # normaliser l'erreur d'angle

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])

        I = np.eye(3)
        self.P = (I - K @ H) @ self.P

    # ---------------------------------------------------------
    #   API PUBLIQUE UTILISÉE PAR main.py
    # ---------------------------------------------------------
    def step(self, vL: float, vR: float, dt: float, camera_pose=None):
        """
        Étape complète EKF :
        1) prédiction avec vL, vR, dt
        2) update avec la caméra si dispo

        Args:
            vL, vR : vitesses roues gauche/droite [mm/s]
            dt     : pas de temps [s]
            camera_pose : (x, y, theta_cam) en radians, ou None si caméra cachée/perdue

        Returns:
            (x_est, y_est, theta_est, Pxx, Pyy, Ptt)
        """
        # 1) PREDICTION à partir des encodeurs
        self._predict(vL, vR, dt)

        # 2) SI caméra → UPDATE, SINON on garde juste la prédiction
        self._update_with_camera(camera_pose)

        x_est, y_est, theta_est = self.x
        return (
            float(x_est),
            float(y_est),
            float(theta_est),
            float(self.P[0, 0]),
            float(self.P[1, 1]),
            float(self.P[2, 2]),
        )
