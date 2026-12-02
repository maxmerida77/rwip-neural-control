# RWIP · Resultados del estudio de Servicio Social

El estudio analiza la estabilización de un péndulo invertido con rueda de reacción bajo cambios de masa y perturbaciones externas. La comparación corresponde al artículo de Maximiliano Merida y César Alejandro Villaseñor Ríos. [Preprint](articulo_preprint_IEEE.pdf)

## Resultados de simulación

El artículo compara un regulador lineal cuadrático (LQR) con un controlador híbrido que añade una neurona adaptativa. La neurona ajusta sus pesos y su sesgo durante la simulación para compensar cambios en la dinámica y pares externos. Los dos controladores se evaluaron con el mismo límite de par de ±2 N·m.

El ITAE integra el error angular absoluto ponderado por el tiempo. Los valores de la tabla II del artículo son menores cuando el error acumulado es menor.

| Escenario simulado | LQR | Híbrido adaptativo |
| --- | ---: | ---: |
| Nominal, inclinación inicial de 20° | 0,51 | 0,10 |
| Masa del brazo de 0,81 kg | 7,30 | 0,25 |
| Par externo constante de 0,6 N·m | 53,43 | 0,14 |

La sección IV-C también recoge un caso de 0,5 kg en el que el LQR obtiene un ITAE de 0,17 frente a 0,18 del híbrido. El artículo documenta resultados numéricos para las condiciones ensayadas.

## Simulador del repositorio

El modelo se integra por Runge-Kutta de cuarto orden. La interfaz permite aplicar perturbaciones, variar parámetros y observar los resultados de los dos controladores. [Modelo dinámico](../src/physics.py) · [Controladores](../src/controllers.py) · [Parámetros nominales](../src/config.py)

El informe inicial estudia el modelo y el efecto de saturar el actuador con una ley de control de demostración. El simulador interactivo del repositorio permite comparar las dos estrategias y variar parámetros o perturbaciones. Su configuración nominal difiere de la tabla I del artículo. Por ejemplo, usa 0,5 m para la distancia del pivote al centro de masa del brazo y 0,0 para la fricción del rotor, mientras que el artículo indica 0,3 m y 0,05, respectivamente. Para reproducir la comparación del artículo hay que reconstruir las condiciones de cada caso.
