import numpy as np
import math


class EKFLocalization:
    """
    EKF simple pour un robot différentiel (Thymio) en unités millimètres.

    État :
        mu = [x_mm, y_mm, theta_rad]

    Entrées :
        vL, vR : vitesses roues gauche/droite en mm/s
        dt     : pas de temps en seconde

    Mesure (caméra) :
        x_cam_mm, y_cam_mm, theta_cam_rad
    """

    def __init__(self, axle_length, x0=0.0, y0=0.0, theta0=0.0):
        # L : entraxe des roues en mm
        self.L = axle_length

        # État initial (x, y, theta)
        self.mu = np.array([x0, y0, theta0], dtype=float)

        # Covariance initiale 3x3 (mm^2, rad^2)
        self.Sigma = np.diag([
            200.0,                      # x
            200.0,                      # y
            (np.deg2rad(15.0))**2       # theta
        ])

        # Bruit de processus Q (encodeurs / modèle de mouvement)
        # -> on n’a pas une confiance énorme dans l’odométrie
        self.Q = np.diag([
            20.0,                       # x
            20.0,                       # y
            (np.deg2rad(5.0))**2        # theta
        ])

        # Bruit de mesure R (caméra)
        # -> on fait plutôt confiance à la caméra
        self.R = np.diag([
            15.0,                       # x
            15.0,                       # y
            (np.deg2rad(2.0))**2        # theta
        ])

    @staticmethod
    def wrap(a):
        """Normalise un angle dans [-pi, pi]."""
        return (a + np.pi) % (2 * np.pi) - np.pi

    # ------------------------------------------------------------------
    #                           PREDICT
    # ------------------------------------------------------------------
    def predict(self, vL, vR, dt):
        """
        Étape de prédiction de l'EKF.

        vL, vR : vitesses des roues en mm/s
        dt     : pas de temps en s
        """
        x, y, th = self.mu

        # Modèle différentiel classique
        v = 0.5 * (vL + vR)        # mm/s
        w = (vR - vL) / self.L     # rad/s

        # Intégration
        x_p  = x + v * math.cos(th) * dt
        y_p  = y + v * math.sin(th) * dt
        th_p = self.wrap(th + w * dt)

        mu_bar = np.array([x_p, y_p, th_p], dtype=float)

        # Jacobienne F = df/dmu (3x3)
        F = np.eye(3)
        F[0, 2] = -v * math.sin(th) * dt   # ∂x'/∂theta
        F[1, 2] =  v * math.cos(th) * dt   # ∂y'/∂theta

        # Propagation de la covariance
        Sigma_bar = F @ self.Sigma @ F.T + self.Q

        # Mise à jour de la prédiction
        self.mu = mu_bar
        self.Sigma = Sigma_bar

    # ------------------------------------------------------------------
    #                           UPDATE
    # ------------------------------------------------------------------
    def update(self, x_cam, y_cam, th_cam):
        """
        Étape de mise à jour (correction) avec la mesure caméra.

        x_cam, y_cam en mm, th_cam en rad.
        """
        z = np.array([x_cam, y_cam, th_cam])

        # h(mu) = [x, y, theta]
        H = np.eye(3)

        z_pred = H @ self.mu
        y = z - z_pred
        y[2] = self.wrap(y[2])   # corriger l’erreur d’angle dans [-pi, pi]

        S = H @ self.Sigma @ H.T + self.R
        K = self.Sigma @ H.T @ np.linalg.inv(S)

        self.mu = self.mu + K @ y
        self.mu[2] = self.wrap(self.mu[2])

        I = np.eye(3)
        self.Sigma = (I - K @ H) @ self.Sigma

    def get_state(self):
        """
        Retourne un état 6D compatible avec ton main :
        [x_mm, y_mm, theta_rad, vx_mm_s, vy_mm_s, w_rad_s]
        Ici vx, vy, w sont mis à 0 (non utilisés par la local_nav).
        """
        x, y, th = self.mu
        return np.array([x, y, th, 0.0, 0.0, 0.0], dtype=float)
