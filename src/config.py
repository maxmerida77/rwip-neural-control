"""
config.py
=========
Parámetros nominales del sistema RWIP y ganancias del controlador LQR.

Todos los valores corresponden a los definidos en el artículo técnico:
"Adaptive Hybrid Control of a Reaction Wheel Inverted Pendulum using
a Single-Neuron ANN with Lyapunov-Stable Online Learning".

Unidades del SI: [kg], [m], [kg·m²], [N·m·s/rad].
"""

import numpy as np

# -----------------------------------------------------------------------
# Constantes físicas
# -----------------------------------------------------------------------
G_NOMINAL: float = 9.81          # Gravedad [m/s²]

# -----------------------------------------------------------------------
# Parámetros nominales del modelo físico
# -----------------------------------------------------------------------
M1_NOM: float = 0.01             # Masa del brazo [kg]
M2_NOM: float = 0.1              # Masa de la rueda de reacción [kg]
L1_NOM: float = 0.5              # Distancia al CM del brazo [m]
L2_NOM: float = 0.35             # Distancia al CM de la rueda [m]
I1_NOM: float = 0.0025           # Momento de inercia del brazo [kg·m²]
I2_NOM: float = 0.104            # Momento de inercia de la rueda [kg·m²]
D1_NOM: float = 0.1              # Fricción viscosa eje principal [N·m·s/rad]
D2_NOM: float = 0.0              # Fricción viscosa rotor [N·m·s/rad]

# -----------------------------------------------------------------------
# Controlador LQR — ganancias calculadas vía ecuación de Riccati
# -----------------------------------------------------------------------
# Estado: x = [θ, dθ/dt, ω]
# K obtenido con Q = diag([...]) y R = [...] (ver artículo, Sección III)
K_LQR: np.ndarray = np.array([-11.0261, -2.6046, -0.3162])

# Factor de escala para normalizar el vector de estado antes de la neurona
SCALE: np.ndarray = np.array([1.0, 5.0, 500.0])

# -----------------------------------------------------------------------
# Parámetros de simulación
# -----------------------------------------------------------------------
DT: float = 0.02                 # Paso de tiempo de la GUI [s]
N_SUB: int = 4                   # Sub-pasos internos RK4 por cuadro
HISTORY_LEN: int = 600           # Muestras visibles en las gráficas
