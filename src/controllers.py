"""
controllers.py
==============
Controladores para el sistema RWIP.

Contiene dos implementaciones:

1. **LQR Clásico** — Realimentación de estado con ganancias fijas K calculadas
   offline mediante la ecuación algebraica de Riccati. Sirve como controlador
   de referencia (baseline).

2. **NeuronController** — Controlador híbrido adaptativo:
   - Base: las mismas ganancias LQR inicializan los pesos W.
   - Compensación: una neurona artificial con activación tanh(·) añade un
     término adaptativo que corrige perturbaciones no modeladas.
   - Aprendizaje en línea: ley de adaptación estable según Lyapunov.
     * Zona muerta en el error: suprime el aprendizaje cuando |e| ≤ ε
       para evitar chattering en estado estacionario.
     * Modificación-σ: término de amortiguamiento en la actualización de W
       que previene la deriva (parameter drift) de los pesos.

Ley de adaptación (ver artículo, Sección IV):
    e    = c₁·θ + c₂·θ̇
    δ    = e · (1 − tanh²(z))          ← gradiente de la neurona
    Ẇ    = α·δ·X_n − σ·(W − W_nom)    ← actualización con σ-modificación
    ḃ    = α·δ                          ← sesgo (bias) adaptativo
"""

import numpy as np
from src.config import K_LQR, SCALE


# -----------------------------------------------------------------------
# 1. Controlador LQR clásico (función utilitaria)
# -----------------------------------------------------------------------

def lqr_control(state: np.ndarray, u_max: float = 2.0) -> float:
    """
    Calcula el par de control LQR con saturación simétrica.

    Parámetros
    ----------
    state : np.ndarray
        Vector de estado [θ, θ̇, ω_rel].
    u_max : float
        Límite de saturación del actuador [N·m].

    Retorna
    -------
    float : Par de control saturado [N·m].
    """
    u = float(-np.dot(K_LQR, state))
    return float(np.clip(u, -u_max, u_max))


# -----------------------------------------------------------------------
# 2. Controlador Neuronal Adaptativo
# -----------------------------------------------------------------------

class NeuronController:
    """
    Controlador híbrido: LQR nominal + neurona adaptativa de una sola capa.

    Atributos
    ---------
    alpha   : float  — Tasa de aprendizaje.
    u_scale : float  — Escala del actuador (satura la salida de tanh).
    c1, c2  : float  — Coeficientes de la superficie de deslizamiento de error.
    W       : ndarray — Pesos sinápticos (3 entradas → 1 neurona).
    b       : float   — Sesgo (bias) adaptativo.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        u_scale: float = 2.0,
        c1: float = 1.0,
        c2: float = 0.3,
    ) -> None:
        self.alpha = alpha
        self.u_scale = u_scale
        self.c1 = c1
        self.c2 = c2
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """
        Inicializa W con las ganancias LQR normalizadas y b = 0.
        Garantiza que la neurona parte comportándose como el LQR nominal.
        """
        s = max(self.u_scale, 1e-6)
        self.W: np.ndarray = np.array(
            [-K_LQR[0] / s, -K_LQR[1] / s, -K_LQR[2] / s]
        )
        self.b: float = 0.0

    # ------------------------------------------------------------------
    def compute(self, state: np.ndarray, learn: bool = True) -> float:
        """
        Calcula el par de control neuronal y actualiza los parámetros.

        Parámetros
        ----------
        state : np.ndarray
            Vector de estado [θ, θ̇, ω_rel].
        learn : bool
            Si True, ejecuta la ley de adaptación online.

        Retorna
        -------
        float : Par de control [N·m].
        """
        # --- Normalización del estado ---
        Xn = state / SCALE
        Xn[2] = np.clip(Xn[2], -1.5, 1.5)   # Saturación de velocidad de rueda

        # --- Salida de la neurona ---
        z = float(np.dot(self.W, Xn) + self.b)
        A = float(np.tanh(z))
        u = self.u_scale * A

        # --- Adaptación online (Lyapunov) ---
        if learn and self.alpha > 0:
            e = self.c1 * state[0] + self.c2 * state[1]   # Error combinado
            delta = e * (1.0 - A ** 2)                     # Regla delta (gradiente)

            # Zona muerta: evita aprendizaje innecesario en estado estacionario
            UMBRAL_ERROR = 0.05
            if abs(e) > UMBRAL_ERROR:
                s = max(self.u_scale, 1e-6)
                W_nominal = np.array(
                    [-K_LQR[0] / s, -K_LQR[1] / s, -K_LQR[2] / s]
                )
                sigma = 0.005    # Coeficiente σ-modificación
                self.W = self.W + self.alpha * delta * Xn - sigma * (self.W - W_nominal)
                self.W = np.clip(self.W, -50, 50)

            # Actualización del sesgo (sin zona muerta)
            self.b = np.clip(self.b + self.alpha * delta, -10, 10)

        return u
