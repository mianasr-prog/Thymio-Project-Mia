# localization_filter.py

from ekf_localization import EKFLocalization
import numpy as np
import math
class LocalizationFilter:
    """
    Wrapper très simple autour de l'EKF :

      - prédiction avec les vitesses de roues (vL, vR, dt)
      - correction avec la mesure caméra si disponible

    Les unités doivent être cohérentes avec EKFLocalization :
      - positions en mm
      - vitesses en mm/s
      - angles en radians
    """

    def __init__(
        self,
        axle_length,
        x0=0.0,
        y0=0.0,
        theta0=0.0
    ):
        # EKF en mm (voir ekf_localization.py)
        self.ekf = EKFLocalization(axle_length, x0, y0, theta0)

    # ------------------------------------------------------------------
    def reset_state(self, x, y, theta):
        """
        Reset the EKF state to a new position.
        Useful after kidnapping detection when the robot is relocated.
        
        x, y: position in mm
        theta: orientation in radians
        """
        self.ekf.mu = np.array([x, y, theta, 0.0, 0.0, 0.0], dtype=float)
        # Reset covariance to initial values
        self.ekf.Sigma = np.diag([
            100.0,                       # x (mm^2)
            100.0,                       # y
            (np.deg2rad(10.0))**2,       # theta
            50.0,                        # vx
            50.0,                        # vy
            0.1                          # w
        ])

    # ------------------------------------------------------------------
    def step(self, vL, vR, dt, camera_pose=None):
        """
        Effectue une étape de filtre :

          1) prédiction avec vL, vR, dt
          2) si camera_pose n'est pas None -> update avec caméra

        vL, vR : vitesses roues en mm/s
        dt     : pas de temps en s
        camera_pose : (x_mm, y_mm, theta_rad) ou None
        """

        # 1) PREDICTION
        self.ekf.predict(vL, vR, dt)

        # 2) CORRECTION (si on a une mesure caméra)
        if camera_pose is not None:
            x_cam, y_cam, th_cam = camera_pose
            self.ekf.update(x_cam, y_cam, th_cam)
            print(f"[EKF DEBUG] Camera UPDATE applied: x={x_cam:.1f}, y={y_cam:.1f}, th={math.degrees(th_cam):.1f}°")
        else:
            print(f"[EKF DEBUG] No camera → PREDICTION ONLY with vL={vL:.1f}, vR={vR:.1f}, dt={dt:.3f}")

        # 3) Retourner l'état complet
        return self.ekf.get_state()