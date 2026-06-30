"""
gui.py
======
Interfaz gráfica del Simulador Híbrido RWIP.

Construida con Tkinter + Matplotlib (FigureCanvasTkAgg).

Estructura de la ventana
------------------------
┌──────────────────────────────────────────────────────┐
│  Panel lateral (scrollable)  │  Área de gráficas     │
│  ─ Configuración control     │  ─ Animación 2D        │
│  ─ Parámetros físicos        │  ─ θ(t) comparativo   │
│  ─ Perturbaciones            │  ─ u(t) comparativo   │
│  ─ Resultados ITAE           │  ─ Bias b(t)          │
│  ─ Exportar CSV              │  ─ Pesos W(t)         │
│                              │  ─ ITAE acumulado     │
└──────────────────────────────────────────────────────┘

El bucle de simulación se ejecuta vía `root.after(20, _loop)` (≈50 Hz),
sincronizado con el paso de integración dt = 0.02 s.
"""

import csv
import tkinter as tk
from collections import deque
from tkinter import filedialog, ttk

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src.config import (
    D2_NOM, HISTORY_LEN, I2_NOM, L2_NOM,
    M1_NOM, M2_NOM, L1_NOM, I1_NOM, D1_NOM,
)
from src.controllers import NeuronController, lqr_control
from src.physics import Pendulum


class App:
    """Ventana principal del simulador RWIP."""

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Simulador Híbrido — IPN UPIITA")

        # ---- Modelos y controladores ----
        self.pend_nn = Pendulum()
        self.pend_lqr = Pendulum()
        self.neuron = NeuronController()

        # ---- Estado de la simulación ----
        self.running: bool = False
        self.t: float = 0.0
        self.itae_nn: float = 0.0
        self.itae_lqr: float = 0.0

        # ---- Historiales circulares ----
        N = HISTORY_LEN
        self.h_ang_nn   = deque([0.0] * N, maxlen=N)
        self.h_ang_lqr  = deque([0.0] * N, maxlen=N)
        self.h_u_nn     = deque([0.0] * N, maxlen=N)
        self.h_u_lqr    = deque([0.0] * N, maxlen=N)
        self.h_b        = deque([0.0] * N, maxlen=N)
        self.h_w1       = deque([0.0] * N, maxlen=N)
        self.h_w2       = deque([0.0] * N, maxlen=N)
        self.h_w3       = deque([0.0] * N, maxlen=N)
        self.h_itae_nn  = deque([0.0] * N, maxlen=N)
        self.h_itae_lqr = deque([0.0] * N, maxlen=N)

        # ---- Construcción de la UI ----
        self._build_ui()
        self._init_plots()
        self._loop()

    # ==================================================================
    # CONSTRUCCIÓN DE LA INTERFAZ
    # ==================================================================

    def _build_ui(self) -> None:
        """Construye todos los widgets del panel lateral y el área de gráficas."""
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True)

        # ---- Panel lateral scrollable ----
        side_panel_container = ttk.Frame(main_container, width=310)
        side_panel_container.pack(side=tk.LEFT, fill=tk.Y)
        side_panel_container.pack_propagate(False)

        canvas = tk.Canvas(side_panel_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            side_panel_container, orient="vertical", command=canvas.yview
        )
        self.scrollable_frame = ttk.Frame(canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw", width=290)
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Scroll con rueda del ratón (sólo cuando el cursor está en el panel)
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind("<Enter>", lambda _: canvas.bind_all("<MouseWheel>", _on_mousewheel))
        canvas.bind("<Leave>", lambda _: canvas.unbind_all("<MouseWheel>"))

        P = self.scrollable_frame

        # ── Sección: Configuración de Control ──
        ttk.Label(P, text="CONFIGURACIÓN CONTROL", font=("Arial", 9, "bold")).pack(
            anchor=tk.W, pady=(5, 0)
        )
        self.e_ang    = self._add_entry(P, "Ángulo ini [deg]:", "5.0")
        self.e_alpha  = self._add_entry(P, "Alpha (Aprendizaje):", "0.1")
        self.e_uscale = self._add_entry(P, "u_scale (Actuador):", "2.0")
        self.e_umax   = self._add_entry(P, "Sat. LQR [N·m]:", "2.0")

        # ── Sección: Parámetros Físicos ──
        ttk.Separator(P).pack(fill=tk.X, pady=10)
        ttk.Label(P, text="PARÁMETROS FÍSICOS REALES", font=("Arial", 9, "bold")).pack(
            anchor=tk.W
        )
        self.sld_m1 = self._add_slider(P, "Masa Brazo (m1):", 0.005, 2.5, M1_NOM)
        self.sld_m2 = self._add_slider(P, "Masa Rueda (m2):", 0.05, 0.3, M2_NOM)
        self.sld_L1 = self._add_slider(P, "Longitud Brazo (l1):", 0.2, 0.8, L1_NOM)
        self.sld_I1 = self._add_slider(P, "Inercia Brazo (I1):", 0.001, 0.01, I1_NOM)
        self.sld_d1 = self._add_slider(P, "Fricción Eje (d1):", 0.0, 0.6, D1_NOM)

        ttk.Button(P, text="INICIAR / RESET", command=self.start).pack(
            fill=tk.X, pady=10
        )

        # ── Sección: Perturbaciones Externas ──
        ttk.Label(P, text="PERTURBACIÓN EXTERNA", font=("Arial", 9, "bold")).pack(
            anchor=tk.W
        )
        self.e_dist = self._add_entry(P, "Viento Constante [N·m]:", "0.20")
        btn_f = ttk.Frame(P)
        btn_f.pack()
        ttk.Button(btn_f, text="Aplicar", command=self._apply_dist).grid(
            row=0, column=0, padx=2
        )
        ttk.Button(btn_f, text="Quitar", command=self._remove_dist).grid(
            row=0, column=1, padx=2
        )

        self.e_push = self._add_entry(P, "Golpe impulsivo:", "2.0")
        btn_f2 = ttk.Frame(P)
        btn_f2.pack(pady=2)
        ttk.Button(btn_f2, text="<< Izq", command=lambda: self._push(-1)).grid(
            row=0, column=0, padx=2
        )
        ttk.Button(btn_f2, text="Der >>", command=lambda: self._push(1)).grid(
            row=0, column=1, padx=2
        )

        # ── Sección: Exportar y Resultados ──
        ttk.Separator(P).pack(fill=tk.X, pady=10)
        ttk.Button(P, text="💾 Exportar Datos a CSV", command=self._exportar_csv).pack(
            fill=tk.X, pady=5
        )

        ttk.Label(P, text="RESULTADOS", font=("Arial", 9, "bold")).pack(
            anchor=tk.W, pady=(5, 0)
        )
        self.lbl_t = ttk.Label(P, text="t:  0.0 s", font=("Courier", 10))
        self.lbl_t.pack(anchor=tk.W)

        self.lbl_itae_nn  = ttk.Label(
            P, text="ITAE Neurona: --", font=("Courier", 10), foreground="#e63946"
        )
        self.lbl_itae_lqr = ttk.Label(
            P, text="ITAE LQR:     --", font=("Courier", 10), foreground="#3a86ff"
        )
        self.lbl_winner = ttk.Label(P, text="", font=("Arial", 10, "bold"))
        for lbl in (self.lbl_itae_nn, self.lbl_itae_lqr, self.lbl_winner):
            lbl.pack(anchor=tk.W, pady=1)

        # ── Área de gráficas (panel derecho) ──
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = plt.Figure(figsize=(10, 10), dpi=90)
        self.canvas_plt = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas_plt.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    def _add_entry(self, parent: ttk.Frame, label: str, default: str) -> ttk.Entry:
        """Crea un par etiqueta + campo de entrada."""
        ttk.Label(parent, text=label, font=("Courier", 9)).pack(anchor=tk.W)
        e = ttk.Entry(parent, width=15)
        e.insert(0, default)
        e.pack(anchor=tk.W, pady=2)
        return e

    def _add_slider(
        self,
        parent: ttk.Frame,
        text: str,
        f: float,
        t: float,
        d: float,
    ) -> ttk.Scale:
        """Crea un slider con etiqueta de valor en tiempo real."""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X)
        ttk.Label(frame, text=text, font=("Arial", 8)).pack(side=tk.LEFT)
        v_lbl = ttk.Label(
            frame, text=f"{d:.3f}", font=("Courier", 8), foreground="blue"
        )
        v_lbl.pack(side=tk.RIGHT)
        s = ttk.Scale(
            parent,
            from_=f,
            to=t,
            orient=tk.HORIZONTAL,
            command=lambda v: v_lbl.config(text=f"{float(v):.3f}"),
        )
        s.set(d)
        s.pack(fill=tk.X, pady=(0, 5))
        return s

    # ==================================================================
    # INICIALIZACIÓN DE GRÁFICAS
    # ==================================================================

    def _init_plots(self) -> None:
        """Crea los ejes y las líneas de Matplotlib embebidas en Tkinter."""

        # ── 1. Animación 2D del péndulo ──
        self.ax_pend = self.fig.add_subplot(4, 2, (1, 2))
        self.ax_pend.set_xlim(-0.60, 0.60)
        self.ax_pend.set_ylim(-0.05, 0.40)
        self.ax_pend.set_aspect("equal")
        self.ax_pend.set_facecolor("#0a0a18")
        self.ax_pend.tick_params(colors="#555")
        for spine in self.ax_pend.spines.values():
            spine.set_edgecolor("#222")

        for cx, lbl, clr in [
            (-0.30, "LQR Nominal", "#3a86ff"),
            (0.30, "Híbrido (Neurona)", "#e63946"),
        ]:
            self.ax_pend.plot(
                [cx - 0.08, cx + 0.08], [0, 0], lw=4, color="#444", solid_capstyle="round"
            )
            self.ax_pend.text(
                cx, -0.04, lbl, color=clr, fontsize=9, ha="center", fontweight="bold"
            )

        self.pline_lqr, = self.ax_pend.plot([], [], "o-", lw=6, color="#3a86ff", markersize=9)
        self.pline_nn,  = self.ax_pend.plot([], [], "o-", lw=6, color="#e63946", markersize=9)
        self.pwh_lqr = plt.Circle((-0.30, 0), 0.03, color="#3a86ff", zorder=4)
        self.pwh_nn  = plt.Circle((0.30, 0),  0.03, color="#e63946", zorder=4)
        self.ax_pend.add_patch(self.pwh_lqr)
        self.ax_pend.add_patch(self.pwh_nn)

        # ── 2–6. Gráficas de rendimiento ──
        self.ax_ang  = self.fig.add_subplot(4, 2, 3)
        self.ax_u    = self.fig.add_subplot(4, 2, 4)
        self.ax_b    = self.fig.add_subplot(4, 2, 5)
        self.ax_w    = self.fig.add_subplot(4, 2, 6)
        self.ax_itae = self.fig.add_subplot(4, 2, (7, 8))

        # θ(t)
        self.ax_ang.set_title("θ [deg] — Setpoint=0°", fontsize=9)
        self.ax_ang.axhline(0, color="gray", lw=1.2, ls="--")
        self.c_ang_lqr, = self.ax_ang.plot([], [], color="#3a86ff", lw=1.3, alpha=0.8, label="LQR")
        self.c_ang_nn,  = self.ax_ang.plot([], [], color="#e63946", lw=1.3, label="Neurona")
        self.ax_ang.legend(fontsize=7, loc="upper right")

        # u(t)
        self.ax_u.set_title("Control u [N·m]", fontsize=9)
        self.ax_u.axhline(0, color="gray", lw=0.8, ls="--")
        self.c_u_lqr, = self.ax_u.plot([], [], color="#3a86ff", lw=1.2, alpha=0.7, label="LQR")
        self.c_u_nn,  = self.ax_u.plot([], [], color="#e63946", lw=1.2, label="Neurona")
        self.ax_u.legend(fontsize=7, loc="upper right")

        # b(t)
        self.ax_b.set_title("Bias b (Compensador Externa)", fontsize=9)
        self.ax_b.axhline(0, color="#444", lw=0.8, ls="--")
        self.ax_b.set_facecolor("#0d1a0d")
        self.c_b, = self.ax_b.plot([], [], color="#2ecc71", lw=1.5)

        # W(t)
        self.ax_w.set_title("Pesos W (Compensadores Internos)", fontsize=9)
        self.ax_w.set_facecolor("#1a1a2e")
        self.c_w1, = self.ax_w.plot([], [], color="#ff9f43", lw=1.5, label="W1 (θ)")
        self.c_w2, = self.ax_w.plot([], [], color="#00d2d3", lw=1.5, label="W2 (dθ)")
        self.c_w3, = self.ax_w.plot([], [], color="#feca57", lw=1.5, label="W3 (ω)")
        self.ax_w.legend(fontsize=7, loc="upper right")

        # ITAE
        self.ax_itae.set_title("Rendimiento ITAE (Menor es mejor)", fontsize=9)
        self.c_itae_lqr, = self.ax_itae.plot([], [], color="#3a86ff", lw=1.5, label="LQR")
        self.c_itae_nn,  = self.ax_itae.plot([], [], color="#e63946", lw=1.5, label="Neurona")
        self.ax_itae.legend(fontsize=7, loc="upper left")

        for ax_i in (self.ax_ang, self.ax_b, self.ax_u, self.ax_w, self.ax_itae):
            ax_i.set_xlim(0, HISTORY_LEN)
            ax_i.tick_params(labelsize=7)

        self.fig.tight_layout(pad=1.5)

    # ==================================================================
    # ACCIONES DE LOS BOTONES
    # ==================================================================

    def start(self) -> None:
        """Reinicia la simulación con los parámetros actuales del panel."""
        try:
            ang = float(self.e_ang.get())
            self.neuron.alpha   = float(self.e_alpha.get())
            self.neuron.u_scale = float(self.e_uscale.get())
        except ValueError:
            ang = 5.0

        self.pend_nn.reset(ang)
        self.pend_lqr.reset(ang)
        self.pend_nn.disturbance = 0.0
        self.pend_lqr.disturbance = 0.0
        self.neuron.reset()

        self.t = 0.0
        self.itae_nn = 0.0
        self.itae_lqr = 0.0

        N = HISTORY_LEN
        for h in (
            self.h_ang_nn, self.h_ang_lqr, self.h_u_nn, self.h_u_lqr,
            self.h_b, self.h_w1, self.h_w2, self.h_w3,
            self.h_itae_nn, self.h_itae_lqr,
        ):
            h.clear()
            h.extend([0.0] * N)

        self.running = True

    def _apply_dist(self) -> None:
        """Activa la perturbación constante (viento) en ambas plantas."""
        try:
            d = float(self.e_dist.get())
            self.pend_nn.disturbance = d
            self.pend_lqr.disturbance = d
        except ValueError:
            pass

    def _remove_dist(self) -> None:
        """Elimina cualquier perturbación constante activa."""
        self.pend_nn.disturbance = 0.0
        self.pend_lqr.disturbance = 0.0

    def _push(self, direction: int) -> None:
        """Aplica un golpe impulsivo (cambio instantáneo de velocidad angular)."""
        try:
            mag = float(self.e_push.get())
            self.pend_nn.state[1]  += mag * direction
            self.pend_lqr.state[1] += mag * direction
        except ValueError:
            pass

    def _exportar_csv(self) -> None:
        """Exporta el historial de simulación a un archivo CSV con metadatos."""
        estado_previo = self.running
        self.running = False

        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            title="Guardar resultados de simulación",
        )
        if filepath:
            try:
                with open(filepath, mode="w", newline="") as file:
                    writer = csv.writer(file)

                    # ── Bloque de metadatos ──
                    writer.writerow(["# REPORTE DE SIMULACION - CONTROL HIBRIDO VS LQR"])
                    writer.writerow(["# --- Configuracion del Control ---"])
                    writer.writerow(["# Angulo Inicial [deg]:", self.e_ang.get()])
                    writer.writerow(["# Alpha (Aprendizaje):", self.e_alpha.get()])
                    writer.writerow(["# u_scale (Actuador):", self.e_uscale.get()])
                    writer.writerow(["# Sat. LQR [Nm]:", self.e_umax.get()])
                    writer.writerow(["# --- Parametros Fisicos Reales ---"])
                    writer.writerow(["# Masa Brazo m1 [kg]:", self.sld_m1.get()])
                    writer.writerow(["# Masa Rueda m2 [kg]:", self.sld_m2.get()])
                    writer.writerow(["# Longitud Brazo l1 [m]:", self.sld_L1.get()])
                    writer.writerow(["# Inercia Brazo I1 [kg*m2]:", self.sld_I1.get()])
                    writer.writerow(["# Friccion Eje d1:", self.sld_d1.get()])
                    writer.writerow(["# --- Perturbacion Externa ---"])
                    writer.writerow(["# Viento Constante [Nm]:", self.e_dist.get()])
                    writer.writerow([])   # separador visual

                    # ── Cabecera de datos ──
                    writer.writerow([
                        "Tiempo_[s]", "Angulo_LQR_[deg]", "Angulo_Neurona_[deg]",
                        "Torque_LQR_[Nm]", "Torque_Neurona_[Nm]",
                        "Bias_b", "W1_(theta)", "W2_(dtheta)", "W3_(omega)",
                        "ITAE_LQR", "ITAE_Neurona",
                    ])

                    # ── Volcado de la memoria circular ──
                    dt = self.pend_nn.dt
                    N  = len(self.h_ang_nn)
                    t_array = [self.t - dt * (N - 1 - i) for i in range(N)]

                    for i in range(N):
                        writer.writerow([
                            round(t_array[i], 4),
                            round(self.h_ang_lqr[i], 4), round(self.h_ang_nn[i], 4),
                            round(self.h_u_lqr[i], 4),   round(self.h_u_nn[i], 4),
                            round(self.h_b[i], 4),
                            round(self.h_w1[i], 4), round(self.h_w2[i], 4), round(self.h_w3[i], 4),
                            round(self.h_itae_lqr[i], 4), round(self.h_itae_nn[i], 4),
                        ])
                print(f"Exportación exitosa: {filepath}")
            except Exception as exc:
                print(f"Error al exportar: {exc}")

        self.running = estado_previo

    # ==================================================================
    # BUCLE DE SIMULACIÓN (≈ 50 Hz)
    # ==================================================================

    def _loop(self) -> None:
        """
        Avanza un paso de simulación y actualiza todas las gráficas.
        Se auto-programa con root.after(20, _loop).
        """
        if self.running:
            dt = self.pend_nn.dt
            self.t += dt

            # ── Leer parámetros físicos del panel ──
            m1_r = float(self.sld_m1.get())
            m2_r = float(self.sld_m2.get())
            l1_r = float(self.sld_L1.get())
            I1_r = float(self.sld_I1.get())
            d1_r = float(self.sld_d1.get())

            # ── Controlador Neuronal ──
            u_nn = self.neuron.compute(self.pend_nn.state)
            self.pend_nn.step(u_nn, m1_r, m2_r, l1_r, L2_NOM, I1_r, I2_NOM, d1_r, D2_NOM)

            # ── Controlador LQR ──
            try:
                umax = float(self.e_umax.get())
            except ValueError:
                umax = 2.0
            u_lqr = lqr_control(self.pend_lqr.state, umax)
            self.pend_lqr.step(u_lqr, m1_r, m2_r, l1_r, L2_NOM, I1_r, I2_NOM, d1_r, D2_NOM)

            # ── Índices ITAE ──
            self.itae_nn  += self.t * abs(self.pend_nn.state[0])  * dt
            self.itae_lqr += self.t * abs(self.pend_lqr.state[0]) * dt

            # ── Actualizar historiales ──
            self.h_ang_nn.append(np.degrees(self.pend_nn.state[0]))
            self.h_ang_lqr.append(np.degrees(self.pend_lqr.state[0]))
            self.h_u_nn.append(u_nn)
            self.h_u_lqr.append(u_lqr)
            self.h_b.append(self.neuron.b)
            self.h_w1.append(self.neuron.W[0])
            self.h_w2.append(self.neuron.W[1])
            self.h_w3.append(self.neuron.W[2])
            self.h_itae_nn.append(self.itae_nn)
            self.h_itae_lqr.append(self.itae_lqr)

            # ── Actualizar etiquetas de texto ──
            self.lbl_t.config(text=f"t:  {self.t:.1f} s")
            self.lbl_itae_nn.config(text=f"ITAE Neurona: {self.itae_nn:.2f}")
            self.lbl_itae_lqr.config(text=f"ITAE LQR:     {self.itae_lqr:.2f}")

            if self.itae_nn < self.itae_lqr * 0.98:
                self.lbl_winner.config(text="Neurona GANA ✓", foreground="#2ecc71")
            elif self.itae_lqr < self.itae_nn * 0.98:
                self.lbl_winner.config(text="LQR gana", foreground="#3a86ff")
            else:
                self.lbl_winner.config(text="Empate (~)", foreground="#888")

            # ── Animación 2D ──
            xl = -0.30 + L2_NOM * np.sin(self.pend_lqr.state[0])
            yl =          L2_NOM * np.cos(self.pend_lqr.state[0])
            self.pline_lqr.set_data([-0.30, xl], [0, yl])
            self.pwh_lqr.center = (xl, yl)

            xn = 0.30 + L2_NOM * np.sin(self.pend_nn.state[0])
            yn =         L2_NOM * np.cos(self.pend_nn.state[0])
            self.pline_nn.set_data([0.30, xn], [0, yn])
            self.pwh_nn.center = (xn, yn)

            # ── Actualizar curvas de las gráficas ──
            idx = list(range(HISTORY_LEN))
            self.c_ang_lqr.set_data(idx, list(self.h_ang_lqr))
            self.c_ang_nn.set_data(idx,  list(self.h_ang_nn))
            self.c_u_lqr.set_data(idx,   list(self.h_u_lqr))
            self.c_u_nn.set_data(idx,    list(self.h_u_nn))
            self.c_b.set_data(idx,       list(self.h_b))
            self.c_w1.set_data(idx, list(self.h_w1))
            self.c_w2.set_data(idx, list(self.h_w2))
            self.c_w3.set_data(idx, list(self.h_w3))
            self.c_itae_lqr.set_data(idx, list(self.h_itae_lqr))
            self.c_itae_nn.set_data(idx,  list(self.h_itae_nn))

            # ── Escalas automáticas ──
            all_ang = list(self.h_ang_nn) + list(self.h_ang_lqr)
            ar = max(abs(min(all_ang)), abs(max(all_ang)), 5) * 1.2
            self.ax_ang.set_ylim(-ar, ar)

            blist = list(self.h_b)
            br = max(abs(min(blist)), abs(max(blist)), 0.1) * 1.3
            self.ax_b.set_ylim(-br, br)

            all_w = list(self.h_w1) + list(self.h_w2) + list(self.h_w3)
            self.ax_w.set_ylim(min(all_w) - 0.5, max(all_w) + 0.5)

            all_u = list(self.h_u_nn) + list(self.h_u_lqr)
            ur = max(abs(min(all_u)), abs(max(all_u)), 0.5) * 1.2
            self.ax_u.set_ylim(-ur, ur)

            self.ax_itae.set_ylim(0, max(self.itae_nn, self.itae_lqr) * 1.15 + 0.001)

            self.canvas_plt.draw_idle()

        # Reprogramar el bucle cada 20 ms
        self.root.after(20, self._loop)
