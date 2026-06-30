<div align="center">

# 🌀 RWIP Neural Control

### Adaptive Hybrid Controller for a Reaction Wheel Inverted Pendulum

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557c?style=for-the-badge&logo=matplotlib&logoColor=white)](https://matplotlib.org/)
[![Tkinter](https://img.shields.io/badge/GUI-Tkinter-FF6F61?style=for-the-badge&logo=python&logoColor=white)](https://docs.python.org/3/library/tkinter.html)
[![Status](https://img.shields.io/badge/Status-Research%20Preprint-yellow?style=for-the-badge)](.)
[![IPN](https://img.shields.io/badge/Institution-IPN%20UPIITA-8B0000?style=for-the-badge)](https://www.upiita.ipn.mx/)

<br/>

> **Simulador interactivo** que implementa y compara en tiempo real un **Controlador LQR Clásico** contra un **Controlador Híbrido Adaptativo** (LQR + Red Neuronal de una sola neurona) para la estabilización de un Péndulo Invertido con Rueda de Reacción (RWIP).

<br/>

*Este repositorio contiene el código fuente que sustenta el artículo de investigación:*  
**"Adaptive Hybrid Control of a Reaction Wheel Inverted Pendulum using a Single-Neuron ANN with Lyapunov-Stable Online Learning"**  
*(Enviado para revisión — preprint / reporte técnico interno)*

</div>

---

## 📋 Tabla de Contenidos

- [Descripción del Proyecto](#-descripción-del-proyecto)
- [Base Matemática](#-base-matemática)
- [Arquitectura del Código](#-arquitectura-del-código)
- [Capturas de Pantalla](#-capturas-de-pantalla)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [Guía de la Interfaz Gráfica](#-guía-de-la-interfaz-gráfica)
- [Exportación de Datos](#-exportación-de-datos)
- [Artículo de Investigación](#-artículo-de-investigación)
- [Autores](#-autores)

---

## 🎯 Descripción del Proyecto

El **Péndulo Invertido con Rueda de Reacción (RWIP)** es un sistema sub-actuado canónico en teoría de control, caracterizado por su **inestabilidad inherente** y **no linealidades pronunciadas**. A diferencia del péndulo clásico con carro, el actuador aquí es una rueda de inercia cuya aceleración angular genera el par reactivo necesario para mantener el brazo vertical.

Este proyecto aborda el problema desde una perspectiva de **control inteligente adaptativo**:

| Controlador | Descripción |
|---|---|
| 🔵 **LQR Clásico** | Realimentación de estado con ganancias fijas calculadas offline. Baseline de referencia. |
| 🔴 **Híbrido Adaptativo** | LQR como base + neurona `tanh` con **aprendizaje en línea estabilizado por Lyapunov**. Se adapta ante perturbaciones y variaciones de parámetros no modeladas. |

El simulador permite:
- ✅ Cambiar parámetros físicos **en tiempo real** (masas, inercias, fricción).
- ✅ Inyectar **perturbaciones externas** (viento constante, golpes impulsivos).
- ✅ Observar la **evolución de los pesos neuronales** durante el aprendizaje.
- ✅ Comparar el índice de rendimiento **ITAE** acumulado entre ambos controladores.
- ✅ **Exportar resultados** completos a CSV con metadatos de configuración.

---

## 📐 Base Matemática

### Modelo Dinámico — Euler-Lagrange

Las ecuaciones de movimiento se derivan del formalismo de Euler-Lagrange sobre el Lagrangiano $\mathcal{L} = T - V$:

$$\ddot{\theta} = \frac{\eta g \sin\theta - u - d_1 \dot{\theta} + f_{ext}}{I_{tot}}$$

$$\ddot{\omega}_{rel} = \frac{u - d_2(\dot{\theta} + \omega_{rel})}{I_2} - \ddot{\theta}$$

donde:

| Símbolo | Descripción |
|---|---|
| $\theta$ | Ángulo del brazo respecto a la vertical [rad] |
| $\omega_{rel}$ | Velocidad angular relativa de la rueda [rad/s] |
| $\eta = m_1 l_1 + m_2 l_2$ | Momento estático del sistema |
| $I_{tot} = I_1 + I_2 + m_1 l_1^2 + m_2 l_2^2$ | Inercia total referida al pivote |
| $u$ | Par de control aplicado [N·m] |
| $f_{ext}$ | Perturbación externa [N·m] |

### Integración Numérica — Runge-Kutta 4.º Orden (RK4)

Para garantizar alta precisión numérica, se utiliza el clásico esquema **RK4** con $N_{sub}=4$ sub-pasos por cuadro de simulación:

$$y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)$$

$$k_1 = f(y_n),\quad k_2 = f\!\left(y_n + \tfrac{h}{2}k_1\right),\quad k_3 = f\!\left(y_n + \tfrac{h}{2}k_2\right),\quad k_4 = f(y_n + h\, k_3)$$

Este método tiene error de truncamiento local $\mathcal{O}(h^5)$, lo que garantiza estabilidad y precisión a lo largo de simulaciones prolongadas.

### Controlador LQR Clásico

El LQR minimiza el criterio cuadrático:

$$J = \int_0^\infty \left( \mathbf{x}^T Q \mathbf{x} + u^T R u \right) dt$$

Las ganancias óptimas $K \in \mathbb{R}^{1\times3}$ se obtienen resolviendo la **Ecuación Algebraica de Riccati (ARE)**:

$$u_{LQR} = -K\mathbf{x}, \quad \mathbf{x} = [\theta,\; \dot{\theta},\; \omega_{rel}]^T$$

### Controlador Híbrido — Neurona con Aprendizaje Lyapunov

La salida de control total es:

$$u = u_{scale} \cdot \tanh\!\left(\mathbf{W}^T \mathbf{X}_n + b\right)$$

donde $\mathbf{X}_n = \mathbf{x} \oslash \mathbf{s}$ es el estado normalizado por el factor de escala $\mathbf{s}$.

La **ley de adaptación** se diseña garantizando $\dot{V} \leq 0$ sobre la función de Lyapunov candidata:

$$e = c_1 \theta + c_2 \dot{\theta}$$

$$\delta = e \cdot \text{sech}^2(z) = e \cdot (1 - \tanh^2(z))$$

$$\dot{W} = \alpha \,\delta\, \mathbf{X}_n - \underbrace{\sigma(W - W_{nom})}_{\text{σ-modificación}}$$

$$\dot{b} = \alpha \,\delta$$

Dos mecanismos garantizan robustez:
- **Zona muerta** en $|e|$: previene el chattering en estado estacionario.
- **σ-modificación**: amortigua la deriva de parámetros al anclar $W$ en torno a $W_{nom}$.

### Índice de Rendimiento — ITAE

El criterio ITAE (*Integral of Time-multiplied Absolute Error*) penaliza los errores tardíos:

$$\text{ITAE} = \int_0^T t \,|\theta(t)|\, dt$$

Un ITAE menor indica una respuesta más rápida y con menor error persistente.

---

## 🏗️ Arquitectura del Código

```
rwip-neural-control/
│
├── .gitignore                # 🚫 Excluye __pycache__, venvs y CSVs
├── main.py                   # 🚀 Punto de entrada
├── requirements.txt          # 📦 Dependencias
├── README.md
│
├── src/                      # 🔧 Código fuente modular
│   ├── __init__.py
│   ├── config.py             # ⚙️  Parámetros nominales & constantes
│   ├── physics.py            # 🔬 Planta RWIP (Euler-Lagrange + RK4)
│   ├── controllers.py        # 🤖 LQR clásico + Neurona Adaptativa
│   └── gui.py                # 🖥️  Interfaz Tkinter + Matplotlib
│
├── docs/
│   ├── articulo_preprint_IEEE.pdf  # 📄 Artículo técnico IEEE
│   ├── images/                     # 🖼️  Capturas de pantalla del simulador
│   └── STRUCTURE.md                # Descripción detallada de módulos
│
├── data/                     # 📊 CSVs exportados (ignorados por git)
│   └── .gitkeep
│
└── legacy/
    └── rwip_control.py       # 📦 Monolito original (referencia histórica)
```

### Diagrama de dependencias

```
main.py
  └── src/gui.py (App)
        ├── src/physics.py (Pendulum)
        ├── src/controllers.py (NeuronController, lqr_control)
        └── src/config.py (constantes globales)
```

---

## 🖥️ Capturas de Pantalla

> La interfaz muestra simultáneamente la animación física y 5 gráficas en tiempo real.

*(Ejecuta el simulador para ver la interfaz en acción.)*

---

## ⚙️ Instalación

### Prerequisitos

- Python **3.10** o superior
- `tkinter` (incluido en la distribución estándar de Python en Windows/macOS)

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/<tu-usuario>/rwip-neural-control.git
cd rwip-neural-control

# 2. (Recomendado) Crear un entorno virtual
python -m venv venv

# En Windows:
venv\Scripts\activate
# En Linux/macOS:
source venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar el simulador
python main.py
```

---

## 🚀 Uso

```bash
python main.py
```

Al lanzar el programa se abre la ventana principal del simulador. La simulación **no inicia automáticamente** — es necesario presionar **`INICIAR / RESET`** en el panel lateral.

---

## 🗺️ Guía de la Interfaz Gráfica

La ventana se divide en dos paneles:

### Panel Lateral (izquierda) — Configuración y Control

| Sección | Elemento | Descripción |
|---|---|---|
| **Configuración Control** | `Ángulo ini [deg]` | Ángulo inicial del brazo al resetear |
| | `Alpha (Aprendizaje)` | Tasa de adaptación $\alpha$ de la neurona |
| | `u_scale (Actuador)` | Escala de saturación del par neuronal |
| | `Sat. LQR [N·m]` | Límite de saturación del LQR |
| **Parámetros Físicos** | Sliders `m1`, `m2`, `l1`, `I1`, `d1` | Modifican la **planta real** en tiempo real |
| **Botón principal** | `INICIAR / RESET` | Inicia o reinicia la simulación |
| **Perturbación Externa** | `Viento Constante` + `Aplicar/Quitar` | Activa un par externo continuo [N·m] |
| | `Golpe impulsivo` + `<< Izq / Der >>` | Aplica un cambio brusco de velocidad |
| **Resultados** | `ITAE Neurona / LQR` | Índices de rendimiento acumulados |
| | Indicador ganador | Verde = Neurona supera al LQR en ≥2% |

> 💡 **Tip experimental**: Inicia la simulación con parámetros nominales, observa la convergencia, y luego modifica los sliders de masa o fricción para ver cómo la neurona se adapta mientras el LQR se degrada.

### Panel de Gráficas (derecha)

| Gráfica | Contenido |
|---|---|
| **Animación 2D** | Representación visual de ambos péndulos en paralelo |
| **θ(t) [deg]** | Ángulo del brazo: LQR (azul) vs. Neurona (rojo) |
| **u(t) [N·m]** | Esfuerzo de control de ambos sistemas |
| **Bias b(t)** | Evolución del sesgo adaptativo (compensador de perturbaciones) |
| **Pesos W(t)** | Evolución de los tres pesos sinápticos W₁(θ), W₂(θ̇), W₃(ω) |
| **ITAE acumulado** | Índice de rendimiento acumulado (menor = mejor) |

---

## 💾 Exportación de Datos

El botón **`💾 Exportar Datos a CSV`** pausa la simulación y abre un diálogo para guardar los datos. El archivo generado incluye:

**Bloque de metadatos** (comentado con `#`):
- Condiciones de la prueba: ángulo inicial, alpha, u_scale.
- Parámetros físicos activos al momento de exportar.
- Magnitud de la perturbación externa aplicada.

**Matriz de datos** (11 columnas):
```
Tiempo_[s] | Angulo_LQR_[deg] | Angulo_Neurona_[deg] | Torque_LQR_[Nm] | Torque_Neurona_[Nm]
Bias_b | W1_(theta) | W2_(dtheta) | W3_(omega) | ITAE_LQR | ITAE_Neurona
```

Los datos exportados a `data/` pueden procesarse con scripts de Python o MATLAB para generar las figuras del artículo.

---

## 📄 Artículo de Investigación

El diseño completo del controlador, la prueba de estabilidad por Lyapunov, los parámetros de simulación y los resultados comparativos están documentados en el artículo técnico incluido en este repositorio:

📎 [`articulo_preprint_IEEE.pdf`](./docs/articulo_preprint_IEEE.pdf)

> **Nota**: El artículo fue enviado a una conferencia/revista con formato IEEE y actualmente se encuentra en proceso de revisión. Este repositorio funciona como su **preprint y reporte técnico de soporte**.

---

## 👤 Autores

Desarrollado en el marco de investigación del programa de **Ingeniería en Mecatrónica** — **UPIITA, Instituto Politécnico Nacional (IPN)**, México.

---

<div align="center">

**Instituto Politécnico Nacional · UPIITA**  
*"La Técnica al Servicio de la Patria"*

</div>
