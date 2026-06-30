# Estructura del Repositorio

```
rwip-neural-control/
├── main.py                   # Punto de entrada principal
├── requirements.txt          # Dependencias Python
├── README.md                 # Documentación principal del proyecto
│
├── src/                      # Código fuente modular
│   ├── __init__.py
│   ├── config.py             # Parámetros nominales, ganancias LQR, constantes
│   ├── physics.py            # Modelo dinámico no lineal (RK4)
│   ├── controllers.py        # LQR clásico + Controlador Neuronal Adaptativo
│   └── gui.py                # Interfaz gráfica (Tkinter + Matplotlib)
│
├── docs/                     # Documentación técnica
│   └── STRUCTURE.md          # Este archivo
│
└── data/                     # Datos experimentales exportados
    └── .gitkeep
```

## Descripción de cada módulo

### `src/config.py`
Centraliza todos los parámetros del sistema:
- Constantes físicas nominales (masas, inercias, longitudes, fricciones).
- Ganancias del controlador LQR (`K_LQR`), calculadas offline vía ecuación de Riccati.
- Factor de normalización del estado (`SCALE`).
- Parámetros de simulación (`DT`, `N_SUB`, `HISTORY_LEN`).

### `src/physics.py`
Implementa la clase `Pendulum`:
- Ecuaciones de movimiento derivadas del formalismo de Euler-Lagrange.
- Integración numérica con **Runge-Kutta de 4.º orden (RK4)** con `N_SUB` sub-pasos.
- Soporte para perturbaciones externas constantes (`disturbance`).

### `src/controllers.py`
Contiene dos estrategias de control:
- `lqr_control(state, u_max)` — Función pura para el LQR con saturación.
- `NeuronController` — Clase con aprendizaje online Lyapunov-estable:
  - Activación `tanh`, zona muerta en el error, σ-modificación de pesos.

### `src/gui.py`
Clase `App` con la interfaz gráfica completa:
- Panel lateral scrollable con sliders, entradas y botones.
- Área de gráficas: animación 2D + 5 gráficas de rendimiento.
- Bucle de simulación a ≈50 Hz vía `root.after(20, _loop)`.
- Exportación de datos a CSV con metadatos de configuración.

### `main.py`
Punto de entrada mínimo: inicializa `tk.Tk()` y lanza `App`.
