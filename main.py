"""
main.py
=======
Punto de entrada del Simulador Híbrido RWIP.

Uso
---
    python main.py

Requisitos
----------
    Ver requirements.txt en la raíz del repositorio.
"""

import tkinter as tk

from src.gui import App


def main() -> None:
    """Lanza la ventana principal del simulador."""
    root = tk.Tk()
    root.geometry("1300x850")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
