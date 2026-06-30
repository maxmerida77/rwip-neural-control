import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, filedialog
from collections import deque
import csv

# ====================================================================
# 1. PARÁMETROS NOMINALES (Modelo del Artículo)
# ====================================================================
G_NOMINAL = 9.81
M1_NOM = 0.01      # Masa brazo
M2_NOM = 0.1       # Masa rueda
L1_NOM = 0.5       # Longitud CM brazo
L2_NOM = 0.35      # Longitud rueda
I1_NOM = 0.0025    # Inercia brazo
I2_NOM = 0.104     # Inercia rueda
D1_NOM = 0.1       # Fricción eje principal (Amortiguamiento fuerte)
D2_NOM = 0.0       # Fricción rotor

# Ganancias LQR calculadas mediante la ecuación de Riccati (Script validado)
K_LQR = np.array([-11.0261, -2.6046, -0.3162])
SCALE = np.array([1.0, 5.0, 500.0])

# ====================================================================
# 2. CONTROLADOR HÍBRIDO (NEURONA)
# ====================================================================
class NeuronController:
    def __init__(self, alpha=0.1, u_scale=2.0, c1=1.0, c2=0.3):
        self.alpha   = alpha
        self.u_scale = u_scale
        self.c1      = c1
        self.c2      = c2
        self.reset()

    def reset(self):
        s = max(self.u_scale, 1e-6)
        self.W = np.array([-K_LQR[0]/s, -K_LQR[1]/s, -K_LQR[2]/s])
        self.b = 0.0

    def compute(self, state, learn=True):
        Xn = state / SCALE
        Xn[2] = np.clip(Xn[2], -1.5, 1.5) 
        
        z  = float(np.dot(self.W, Xn) + self.b)
        A  = float(np.tanh(z))
        u  = self.u_scale * A

        if learn and self.alpha > 0:
            e     = self.c1 * state[0] + self.c2 * state[1]
            delta = e * (1.0 - A**2) 
            
            umbral_error = 0.05 
            if abs(e) > umbral_error:
                s = max(self.u_scale, 1e-6)
                W_nominal = np.array([-K_LQR[0]/s, -K_LQR[1]/s, -K_LQR[2]/s])
                sigma = 0.005 
                self.W = self.W + self.alpha * delta * Xn - sigma * (self.W - W_nominal)
                self.W = np.clip(self.W, -50, 50)
            
            self.b = np.clip(self.b + self.alpha * delta, -10, 10)
        return u

# ====================================================================
# 3. PLANTA FÍSICA (MODELO NO LINEAL CON INTEGRACIÓN RK4)
# ====================================================================
class Pendulum:
    def __init__(self):
        self.g = G_NOMINAL
        self.dt = 0.02
        self.N_sub = 4  # Mantenemos los sub-pasos para extra precisión
        self.state = np.zeros(3)
        self.disturbance = 0.0 

    def reset(self, theta0_deg=5.0):
        self.state = np.array([np.radians(theta0_deg), 0.0, 0.0])

    def step(self, u, m1_r, m2_r, l1_r, l2_r, I1_r, I2_r, d1_r, d2_r):
        eta = m1_r * l1_r + m2_r * l2_r
        Itot = I1_r + I2_r + m1_r * (l1_r**2) + m2_r * (l2_r**2)
        dt = self.dt / self.N_sub
        
        # Función auxiliar para evaluar la física en un instante dado
        def get_derivatives(current_state):
            th, dth, ww = current_state
            # Calculamos aceleraciones basadas en el estado actual
            ap = (eta * self.g * np.sin(th) - u - d1_r * dth + self.disturbance) / Itot
            aw = (u - d2_r * (dth + ww)) / I2_r - ap
            # Retornamos el vector de derivadas: [velocidad, aceleración_péndulo, aceleración_rueda]
            return np.array([dth, ap, aw])

        # Integración Numérica: Runge-Kutta de 4to Orden (RK4)
        for _ in range(self.N_sub):
            y = self.state
            
            k1 = get_derivatives(y)
            k2 = get_derivatives(y + 0.5 * dt * k1)
            k3 = get_derivatives(y + 0.5 * dt * k2)
            k4 = get_derivatives(y + dt * k3)
            
            # Promedio ponderado de las 4 pendientes
            self.state = self.state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
        return self.state.copy()

# ====================================================================
# 4. APLICACIÓN PRINCIPAL (GUI)
# ====================================================================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulador Híbrido - IPN UPIITA")
        
        self.pend_nn  = Pendulum()
        self.pend_lqr = Pendulum()
        self.neuron   = NeuronController()

        self.running = False
        self.t       = 0.0
        self.itae_nn = 0.0
        self.itae_lqr= 0.0

        N = 600
        self.h_ang_nn   = deque([0.0]*N, maxlen=N)
        self.h_ang_lqr  = deque([0.0]*N, maxlen=N)
        self.h_u_nn     = deque([0.0]*N, maxlen=N)
        self.h_u_lqr    = deque([0.0]*N, maxlen=N)
        self.h_b        = deque([0.0]*N, maxlen=N)
        self.h_w1       = deque([0.0]*N, maxlen=N)
        self.h_w2       = deque([0.0]*N, maxlen=N)
        self.h_w3       = deque([0.0]*N, maxlen=N)
        self.h_itae_nn  = deque([0.0]*N, maxlen=N)
        self.h_itae_lqr = deque([0.0]*N, maxlen=N)

        self._build_ui()
        self._init_plots()
        self._loop()

    def _build_ui(self):
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True)

        # --- PANEL IZQUIERDO CON SCROLLBAR CORREGIDO ---
        # Aumentamos el ancho para que el scrollbar no se aplaste
        side_panel_container = ttk.Frame(main_container, width=310)
        side_panel_container.pack(side=tk.LEFT, fill=tk.Y)
        side_panel_container.pack_propagate(False)

        canvas = tk.Canvas(side_panel_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(side_panel_container, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw", width=290)
        canvas.configure(yscrollcommand=scrollbar.set)

        # Empaquetamos la barra a la derecha y el canvas ocupa el resto
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Evento para hacer scroll con la rueda del ratón
        def _on_mousewheel(event):
            # Para Windows/Mac (event.delta). En Linux puede requerir <Button-4>/<Button-5>
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")

        # Activamos el scroll solo cuando el mouse está dentro del panel lateral
        canvas.bind("<Enter>", lambda _: canvas.bind_all("<MouseWheel>", _on_mousewheel))
        canvas.bind("<Leave>", lambda _: canvas.unbind_all("<MouseWheel>"))

        P = self.scrollable_frame

        # Configuración Control
        ttk.Label(P, text="CONFIGURACIÓN CONTROL", font=('Arial', 9, 'bold')).pack(anchor=tk.W, pady=(5,0))
        self.e_ang = self._add_entry(P, "Ángulo ini [deg]:", "5.0")
        self.e_alpha = self._add_entry(P, "Alpha (Aprendizaje):", "0.1")
        self.e_uscale = self._add_entry(P, "u_scale (Actuador):", "2.0")
        self.e_umax = self._add_entry(P, "Sat. LQR [N·m]:", "2.0")

        # Parámetros Físicos
        ttk.Separator(P).pack(fill=tk.X, pady=10)
        ttk.Label(P, text="PARÁMETROS FÍSICOS REALES", font=('Arial', 9, 'bold')).pack(anchor=tk.W)
        self.sld_m1 = self._add_slider(P, "Masa Brazo (m1):", 0.005, 2.5, M1_NOM)
        self.sld_m2 = self._add_slider(P, "Masa Rueda (m2):", 0.05, 0.3, M2_NOM)
        self.sld_L1 = self._add_slider(P, "Longitud Brazo (l1):", 0.2, 0.8, L1_NOM)
        self.sld_I1 = self._add_slider(P, "Inercia Brazo (I1):", 0.001, 0.01, I1_NOM)
        self.sld_d1 = self._add_slider(P, "Fricción Eje (d1):", 0.0, 0.6, D1_NOM)

        ttk.Button(P, text="INICIAR / RESET", command=self.start).pack(fill=tk.X, pady=10)

        # Perturbaciones
        ttk.Label(P, text="PERTURBACIÓN EXTERNA", font=('Arial', 9, 'bold')).pack(anchor=tk.W)
        self.e_dist = self._add_entry(P, "Viento Constante [N·m]:", "0.20")
        btn_f = ttk.Frame(P); btn_f.pack()
        ttk.Button(btn_f, text="Aplicar", command=self._apply_dist).grid(row=0, column=0, padx=2)
        ttk.Button(btn_f, text="Quitar", command=self._remove_dist).grid(row=0, column=1, padx=2)

        self.e_push = self._add_entry(P, "Golpe impulsivo:", "2.0")
        btn_f2 = ttk.Frame(P); btn_f2.pack(pady=2)
        ttk.Button(btn_f2, text="<< Izq", command=lambda: self._push(-1)).grid(row=0, column=0, padx=2)
        ttk.Button(btn_f2, text="Der >>", command=lambda: self._push(1)).grid(row=0, column=1, padx=2)

        # Resultados y CSV
        ttk.Separator(P).pack(fill=tk.X, pady=10)
        ttk.Button(P, text="💾 Exportar Datos a CSV", command=self._exportar_csv).pack(fill=tk.X, pady=5)
        
        ttk.Label(P, text="RESULTADOS", font=('Arial', 9, 'bold')).pack(anchor=tk.W, pady=(5,0))
        self.lbl_t = ttk.Label(P, text="t:  0.0 s", font=('Courier', 10))
        self.lbl_t.pack(anchor=tk.W)

        self.lbl_itae_nn  = ttk.Label(P, text="ITAE Neurona: --", font=('Courier', 10), foreground='#e63946')
        self.lbl_itae_lqr = ttk.Label(P, text="ITAE LQR:     --", font=('Courier', 10), foreground='#3a86ff')
        self.lbl_winner   = ttk.Label(P, text="", font=('Arial', 10, 'bold'))
        for l in (self.lbl_itae_nn, self.lbl_itae_lqr, self.lbl_winner):
            l.pack(anchor=tk.W, pady=1)

        # Área de Gráficas
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = plt.Figure(figsize=(10, 10), dpi=90)
        self.canvas_plt = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas_plt.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _add_entry(self, parent, label, default):
        ttk.Label(parent, text=label, font=('Courier', 9)).pack(anchor=tk.W)
        e = ttk.Entry(parent, width=15); e.insert(0, default); e.pack(anchor=tk.W, pady=2)
        return e

    def _add_slider(self, parent, text, f, t, d):
        frame = ttk.Frame(parent); frame.pack(fill=tk.X)
        ttk.Label(frame, text=text, font=('Arial', 8)).pack(side=tk.LEFT)
        v_lbl = ttk.Label(frame, text=f"{d:.3f}", font=('Courier', 8), foreground='blue'); v_lbl.pack(side=tk.RIGHT)
        s = ttk.Scale(parent, from_=f, to=t, orient=tk.HORIZONTAL, command=lambda v: v_lbl.config(text=f"{float(v):.3f}"))
        s.set(d); s.pack(fill=tk.X, pady=(0,5)); return s

    def _init_plots(self):
        # 1. Animación del Péndulo
        self.ax_pend = self.fig.add_subplot(4, 2, (1, 2))
        self.ax_pend.set_xlim(-0.60, 0.60); self.ax_pend.set_ylim(-0.05, 0.40)
        self.ax_pend.set_aspect('equal'); self.ax_pend.set_facecolor('#0a0a18')
        self.ax_pend.tick_params(colors='#555')
        for s in self.ax_pend.spines.values(): s.set_edgecolor('#222')
        
        for cx, lbl, clr in [(-0.30,'LQR Nominal','#3a86ff'),(0.30,'Híbrido (Neurona)','#e63946')]:
            self.ax_pend.plot([cx-.08,cx+.08],[0,0], lw=4, color='#444', solid_capstyle='round')
            self.ax_pend.text(cx, -0.04, lbl, color=clr, fontsize=9, ha='center', fontweight='bold')
            
        self.pline_lqr, = self.ax_pend.plot([],[], 'o-', lw=6, color='#3a86ff', markersize=9)
        self.pline_nn,  = self.ax_pend.plot([],[], 'o-', lw=6, color='#e63946', markersize=9)
        self.pwh_lqr = plt.Circle((-0.30,0), 0.03, color='#3a86ff', zorder=4)
        self.pwh_nn  = plt.Circle(( 0.30,0), 0.03, color='#e63946', zorder=4)
        self.ax_pend.add_patch(self.pwh_lqr); self.ax_pend.add_patch(self.pwh_nn)

        # 2. Gráficas de Rendimiento
        self.ax_ang  = self.fig.add_subplot(4, 2, 3)
        self.ax_u    = self.fig.add_subplot(4, 2, 4)
        self.ax_b    = self.fig.add_subplot(4, 2, 5)
        self.ax_w    = self.fig.add_subplot(4, 2, 6)
        self.ax_itae = self.fig.add_subplot(4, 2, (7, 8))

        self.ax_ang.set_title("θ [deg] — Setpoint=0°", fontsize=9)
        self.ax_ang.axhline(0, color='gray', lw=1.2, ls='--')
        self.c_ang_lqr, = self.ax_ang.plot([],[], color='#3a86ff', lw=1.3, alpha=0.8, label='LQR')
        self.c_ang_nn,  = self.ax_ang.plot([],[], color='#e63946', lw=1.3, label='Neurona')
        self.ax_ang.legend(fontsize=7, loc='upper right')

        self.ax_u.set_title("Control u [N·m]", fontsize=9)
        self.ax_u.axhline(0, color='gray', lw=0.8, ls='--')
        self.c_u_lqr, = self.ax_u.plot([],[], color='#3a86ff', lw=1.2, alpha=0.7, label='LQR')
        self.c_u_nn,  = self.ax_u.plot([],[], color='#e63946', lw=1.2, label='Neurona')
        self.ax_u.legend(fontsize=7, loc='upper right')

        self.ax_b.set_title("Bias b (Compensador Externa)", fontsize=9)
        self.ax_b.axhline(0, color='#444', lw=0.8, ls='--')
        self.ax_b.set_facecolor('#0d1a0d')
        self.c_b, = self.ax_b.plot([],[], color='#2ecc71', lw=1.5)

        self.ax_w.set_title("Pesos W (Compensadores Internos)", fontsize=9)
        self.ax_w.set_facecolor('#1a1a2e')
        self.c_w1, = self.ax_w.plot([],[], color='#ff9f43', lw=1.5, label='W1 (θ)')
        self.c_w2, = self.ax_w.plot([],[], color='#00d2d3', lw=1.5, label='W2 (dθ)')
        self.c_w3, = self.ax_w.plot([],[], color='#feca57', lw=1.5, label='W3 (ω)')
        self.ax_w.legend(fontsize=7, loc='upper right')

        self.ax_itae.set_title("Rendimiento ITAE (Menor es mejor)", fontsize=9)
        self.c_itae_lqr, = self.ax_itae.plot([],[], color='#3a86ff', lw=1.5, label='LQR')
        self.c_itae_nn,  = self.ax_itae.plot([],[], color='#e63946', lw=1.5, label='Neurona')
        self.ax_itae.legend(fontsize=7, loc='upper left')

        for ax_i in (self.ax_ang, self.ax_b, self.ax_u, self.ax_w, self.ax_itae):
            ax_i.set_xlim(0, 600)
            ax_i.tick_params(labelsize=7)
            
        self.fig.tight_layout(pad=1.5)

    def start(self):
        try:
            ang = float(self.e_ang.get())
            self.neuron.alpha   = float(self.e_alpha.get())
            self.neuron.u_scale = float(self.e_uscale.get())
        except: ang = 5.0

        self.pend_nn.reset(ang); self.pend_lqr.reset(ang)
        self.pend_nn.disturbance = 0.0; self.pend_lqr.disturbance = 0.0
        self.neuron.reset()

        self.t = 0.0; self.itae_nn = 0.0; self.itae_lqr = 0.0
        N = 600
        for h in (self.h_ang_nn, self.h_ang_lqr, self.h_u_nn, self.h_u_lqr,
                  self.h_b, self.h_w1, self.h_w2, self.h_w3, 
                  self.h_itae_nn, self.h_itae_lqr):
            h.clear(); h.extend([0.0]*N)
        self.running = True

    def _apply_dist(self):
        try: d = float(self.e_dist.get()); self.pend_nn.disturbance = d; self.pend_lqr.disturbance = d
        except: pass

    def _remove_dist(self): self.pend_nn.disturbance = 0.0; self.pend_lqr.disturbance = 0.0

    def _push(self, d):
        try: mag = float(self.e_push.get()); self.pend_nn.state[1] += mag*d; self.pend_lqr.state[1] += mag*d
        except: pass

    def _exportar_csv(self):
            estado_previo = self.running
            self.running = False
            filepath = filedialog.asksaveasfilename(
                defaultextension=".csv", 
                filetypes=[("CSV", "*.csv")],
                title="Guardar resultados de simulación"
            )
            if filepath:
                try:
                    with open(filepath, mode='w', newline='') as file:
                        writer = csv.writer(file)
                        
                        # --- 1. ENCABEZADO DE METADATOS (CONDICIONES DE LA PRUEBA) ---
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
                        writer.writerow([]) # Línea en blanco para separar visualmente
                        
                        # --- 2. MATRIZ DE DATOS ---
                        # Encabezados de las columnas
                        writer.writerow([
                            "Tiempo_[s]", "Angulo_LQR_[deg]", "Angulo_Neurona_[deg]", 
                            "Torque_LQR_[Nm]", "Torque_Neurona_[Nm]", 
                            "Bias_b", "W1_(theta)", "W2_(dtheta)", "W3_(omega)", 
                            "ITAE_LQR", "ITAE_Neurona"
                        ])
                        
                        dt = self.pend_nn.dt
                        N = len(self.h_ang_nn)
                        t_array = [self.t - dt * (N - 1 - i) for i in range(N)]
                        
                        # Volcado de la memoria circular
                        for i in range(N):
                            writer.writerow([
                                round(t_array[i], 4), 
                                round(self.h_ang_lqr[i], 4), round(self.h_ang_nn[i], 4), 
                                round(self.h_u_lqr[i], 4), round(self.h_u_nn[i], 4), 
                                round(self.h_b[i], 4), 
                                round(self.h_w1[i], 4), round(self.h_w2[i], 4), round(self.h_w3[i], 4), 
                                round(self.h_itae_lqr[i], 4), round(self.h_itae_nn[i], 4)
                            ])
                    print(f"Exportación exitosa con parámetros en: {filepath}")
                except Exception as e: 
                    print(f"Error al exportar: {e}")
            self.running = estado_previo

    def _loop(self):
        if self.running:
            dt = self.pend_nn.dt
            self.t += dt

            m1_r, m2_r = float(self.sld_m1.get()), float(self.sld_m2.get())
            l1_r, I1_r, d1_r = float(self.sld_L1.get()), float(self.sld_I1.get()), float(self.sld_d1.get())
            
            u_nn = self.neuron.compute(self.pend_nn.state)
            self.pend_nn.step(u_nn, m1_r, m2_r, l1_r, L2_NOM, I1_r, I2_NOM, d1_r, D2_NOM)

            try: umax = float(self.e_umax.get())
            except: umax = 2.0
            
            u_lqr = float(np.clip(-np.dot(K_LQR, self.pend_lqr.state), -umax, umax))
            self.pend_lqr.step(u_lqr, m1_r, m2_r, l1_r, L2_NOM, I1_r, I2_NOM, d1_r, D2_NOM)

            self.itae_nn  += self.t * abs(self.pend_nn.state[0])  * dt
            self.itae_lqr += self.t * abs(self.pend_lqr.state[0]) * dt

            self.h_ang_nn.append(np.degrees(self.pend_nn.state[0])); self.h_ang_lqr.append(np.degrees(self.pend_lqr.state[0]))
            self.h_u_nn.append(u_nn); self.h_u_lqr.append(u_lqr)
            self.h_b.append(self.neuron.b)
            self.h_w1.append(self.neuron.W[0]); self.h_w2.append(self.neuron.W[1]); self.h_w3.append(self.neuron.W[2])
            self.h_itae_nn.append(self.itae_nn); self.h_itae_lqr.append(self.itae_lqr)

            # Textos UI
            self.lbl_t.config(text=f"t:  {self.t:.1f} s")
            self.lbl_itae_nn.config(text=f"ITAE Neurona: {self.itae_nn:.2f}")
            self.lbl_itae_lqr.config(text=f"ITAE LQR:     {self.itae_lqr:.2f}")

            if self.itae_nn < self.itae_lqr * 0.98: self.lbl_winner.config(text="Neurona GANA ✓", foreground='#2ecc71')
            elif self.itae_lqr < self.itae_nn * 0.98: self.lbl_winner.config(text="LQR gana", foreground='#3a86ff')
            else: self.lbl_winner.config(text="Empate (~)", foreground='#888')

            # Animaciones del Péndulo
            xl = -0.30 + L2_NOM*np.sin(self.pend_lqr.state[0])
            yl =         L2_NOM*np.cos(self.pend_lqr.state[0])
            self.pline_lqr.set_data([-0.30, xl],[0, yl])
            self.pwh_lqr.center = (xl, yl)
            
            xn =  0.30 + L2_NOM*np.sin(self.pend_nn.state[0])
            yn =         L2_NOM*np.cos(self.pend_nn.state[0])
            self.pline_nn.set_data([0.30, xn],[0, yn])
            self.pwh_nn.center = (xn, yn)

            # Actualizar Curvas
            idx = list(range(600))
            self.c_ang_lqr.set_data(idx, list(self.h_ang_lqr)); self.c_ang_nn.set_data(idx, list(self.h_ang_nn))
            self.c_u_lqr.set_data(idx, list(self.h_u_lqr)); self.c_u_nn.set_data(idx, list(self.h_u_nn))
            self.c_b.set_data(idx, list(self.h_b))
            self.c_w1.set_data(idx, list(self.h_w1)); self.c_w2.set_data(idx, list(self.h_w2)); self.c_w3.set_data(idx, list(self.h_w3))
            self.c_itae_lqr.set_data(idx, list(self.h_itae_lqr)); self.c_itae_nn.set_data(idx, list(self.h_itae_nn))

            # Escalas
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

        self.root.after(20, self._loop)

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1300x850") 
    App(root)
    root.mainloop()