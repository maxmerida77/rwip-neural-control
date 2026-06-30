"""
physics.py
==========
Modelo dinámico no lineal del Péndulo Invertido con Rueda de Reacción (RWIP).

Las ecuaciones de movimiento se derivan mediante el formalismo de Euler-Lagrange:

    (I_tot) * θ̈  = η·g·sin(θ) - u - d₁·θ̇ + f_ext
    I₂     * ω̈_rel = (u - d₂·(θ̇ + ω_rel)) / I₂ - θ̈

donde:
    η     = m₁·l₁ + m₂·l₂   (momento estático)
    I_tot = I₁ + I₂ + m₁·l₁² + m₂·l₂²   (inercia total referida al pivote)
    θ     = ángulo del brazo [rad]
    ω_rel = velocidad angular relativa de la rueda [rad/s]

La integración numérica se realiza con Runge-Kutta de 4.º orden (RK4)
con N_sub sub-pasos por cuadro de simulación para garantizar alta precisión.

Vector de estado: x = [θ, θ̇, ω_rel]
"""

import numpy as np
from src.config import G_NOMINAL, DT, N_SUB


class Pendulum:
    """Planta física no lineal del RWIP integrada con RK4."""

    def __init__(self) -> None:
        self.g: float = G_NOMINAL
        self.dt: float = DT
        self.N_sub: int = N_SUB
        self.state: np.ndarray = np.zeros(3)   # [θ, θ̇, ω_rel]
        self.disturbance: float = 0.0           # Perturbación externa [N·m]

    # ------------------------------------------------------------------
    def reset(self, theta0_deg: float = 5.0) -> None:
        """Reinicia el estado con un ángulo inicial dado en grados."""
        self.state = np.array([np.radians(theta0_deg), 0.0, 0.0])

    # ------------------------------------------------------------------
    def step(
        self,
        u: float,
        m1_r: float, m2_r: float,
        l1_r: float, l2_r: float,
        I1_r: float, I2_r: float,
        d1_r: float, d2_r: float,
    ) -> np.ndarray:
        """
        Avanza la simulación un paso de tiempo dt usando RK4.

        Parámetros
        ----------
        u     : Par de control aplicado [N·m]
        m1_r  : Masa real del brazo [kg]
        m2_r  : Masa real de la rueda [kg]
        l1_r  : Longitud real al CM del brazo [m]
        l2_r  : Longitud real al CM de la rueda [m]
        I1_r  : Inercia real del brazo [kg·m²]
        I2_r  : Inercia real de la rueda [kg·m²]
        d1_r  : Fricción viscosa real del eje principal [N·m·s/rad]
        d2_r  : Fricción viscosa real del rotor [N·m·s/rad]

        Retorna
        -------
        np.ndarray : Nuevo vector de estado [θ, θ̇, ω_rel]
        """
        eta = m1_r * l1_r + m2_r * l2_r
        Itot = I1_r + I2_r + m1_r * (l1_r ** 2) + m2_r * (l2_r ** 2)
        dt_sub = self.dt / self.N_sub

        def _derivatives(s: np.ndarray) -> np.ndarray:
            th, dth, ww = s
            # Aceleración angular del brazo (Ec. de Euler-Lagrange linealizada)
            ap = (eta * self.g * np.sin(th) - u - d1_r * dth + self.disturbance) / Itot
            # Aceleración angular relativa de la rueda
            aw = (u - d2_r * (dth + ww)) / I2_r - ap
            return np.array([dth, ap, aw])

        # ---- Integración RK4 con N_sub sub-pasos ----
        for _ in range(self.N_sub):
            y = self.state
            k1 = _derivatives(y)
            k2 = _derivatives(y + 0.5 * dt_sub * k1)
            k3 = _derivatives(y + 0.5 * dt_sub * k2)
            k4 = _derivatives(y + dt_sub * k3)
            self.state = y + (dt_sub / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        return self.state.copy()
