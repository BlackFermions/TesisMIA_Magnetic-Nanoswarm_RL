# Hallazgos en el código de Medany et al. (2025)

Revisión del repositorio público del paper, hecha el 15 de diciembre de 2026 para entender por qué la recompensa 1/(d+ε) les funciona y a nosotros no en R1.

- Paper. Medany, M. et al. (2025). Nature Machine Intelligence 7, 1076–1090. https://doi.org/10.1038/s42256-025-01054-2
- Código. https://github.com/M-Medany/Model-Based-Reinforcement-Learning-for-Ultrasound-Driven-Autonomous-Microrobots (commit 6bd9521, del 2 de agosto de 2026). El paper lo cita en la sección Code availability.
- Copia local, solo código y configuraciones, sin los datos. `C:\Users\Numpy\Documents\tesis\Medany`

El repositorio tiene varias configuraciones. Se tomó `scripts/config_sim_6_envs.yaml`, que es la que cargan `scripts/train_dreamer_game.py` (línea 12) y `scripts/train_ppo_game.py` (línea 20). No se puede asegurar que cada figura del paper use exactamente esta configuración.

## 1. La recompensa en el código

| Elemento | Valor | Archivo y línea |
|---|---|---|
| Forma | `reward_step*(1/(x+0.1)) + const` | `environments/microrobot_env.py:41` |
| ε | 0.1, fijo en el código | `environments/microrobot_env.py:41` |
| reward_step (el γ del paper) | 0.001 | `scripts/config_sim_6_envs.yaml:25` |
| const (el −λ del paper) | −0.01 | `scripts/config_sim_6_envs.yaml:26` |
| Recompensa por llegar (α) | 10 | `scripts/config_sim_6_envs.yaml:23` |
| Castigo por choque (β) | −2, y el episodio termina | `config_sim_6_envs.yaml:24`, `environments/game_env_dreamer_cont.py:93-96` |
| Otras formas disponibles | linear, quadratic, log, inverse_squared | `environments/microrobot_env.py:33-44` |

La distancia se divide por el tamaño del mundo simulado (512 píxeles), así que también está normalizada (`game_env_dreamer_cont.py:61-64`). Con ε = 0.1 y d normalizada, la fórmula es la misma que la nuestra.

## 2. Cómo está planteada la tarea

| Elemento | Valor | Archivo y línea |
|---|---|---|
| Ubicación de la meta | Al azar, a como mucho 0.2 del robot en cada eje y a no menos de 0.04 | `MAX_DISTANCE_TARGET_POINT` y `MIN_DISTANCE_TO_NEW_TARGET` en `config_sim_6_envs.yaml:51-52`, función `find_legal_point_target_close` en `microrobot_env.py:140-173` |
| Distancia inicial d₀ | Media 0.16, entre 0.08 y 0.22 en el 80 % de los casos, máximo 0.28 (simulación de la regla anterior) | |
| Radio de llegada r | Unos 19 píxeles por eje, alrededor de 0.04 normalizado | `game_env_dreamer_cont.py:91,98`, `TARGET_REACHED_TOLERANCE: 1.5` y `BUBBLE_RADIUS: 1.5` en la configuración |
| Avance por paso | 1 a 5 píxeles, alrededor de 0.006 normalizado | `MIN_AMPLITUDE` y `MAX_AMPLITUDE`, `game_env_dreamer_rand_freq.py:61` |
| Repetición de acción | 4 pasos por decisión | `MaxAndSkipEnv(env, 4)` en `train_dreamer_game.py:169` |
| Punto de partida | Donde terminó el episodio anterior. En el 70 % de los reinicios se mueve a un punto al azar dentro del canal | `reset` en `game_env_dreamer_cont.py:115-152`, `RANDOM_MOVE_PROBABILITY: 0.70` |
| Nueva meta | Después de llegar, se elige otra meta cerca de la posición actual | `game_env_dreamer_cont.py:141-143` |

## 3. Comparación con nuestra recompensa en R1

Mismo ε = 0.1 en ambos casos.

| Medida | Medany, d₀ = 0.08 | Medany, d₀ = 0.15 | Medany, d₀ = 0.25 | Nosotros, d₀ = 1 |
|---|---|---|---|---|
| Radio de llegada r | 0.04 | 0.04 | 0.04 | 0 |
| Pendiente en la llegada / pendiente al inicio | 1.7 | 3.2 | 6.3 | 121 |
| % del premio de distancia en el primer 17 % del tramo | 13.7 | 10.3 | 7.6 | 1.8 |
| % del premio en la primera mitad | 44 | 36 | 29 | 8.3 |
| % del premio en el último 10 % | 13 | 17 | 22 | 55 |

| Medida | Medany | Nosotros |
|---|---|---|
| Pasos para llegar | Unos 19, o 5 decisiones con la repetición de 4 | Unos 1200 |
| Peso del premio de llegar visto desde el inicio, con γ = 0.995 | Alrededor de 0.98 | Alrededor de 0.002 |
| Pared detrás del punto de partida | No | Sí (t < 0 se rechaza) |

La forma de 1/(d+ε) depende de la razón entre r + ε y d₀. En Medany esa razón es cercana a 1 (0.14 frente a 0.16), por eso su curva es casi pareja. En nuestro caso es 0.1, porque el tramo cubre todo el recorrido.

## 4. Recorrido por tramos

En el paper, el simulador "focuses primarily on local path-planning and obstacle avoidance" (Methods, Simulation environment). En los experimentos físicos con acciones continuas se usó RRT* para planear la ruta, "which ensured optimal navigation paths" (Results). En la Fig. 4e–g el robot alcanza "three predefined targets" uno tras otro.

En el código, `environments/env_camera_sweeping_rrt.py` (líneas 41-43) toma la meta del siguiente punto de la ruta planeada (`out["next_waypoint"]`). El planificador también elige el piezo que se activa (línea 54).

La ruta global de A a B la resuelve un planificador clásico (RRT*), y el agente de RL solo aprende a llegar al siguiente punto intermedio, que siempre está cerca.

## 5. Preguntas abiertas

- Si nuestra tarea se plantea por tramos (por ejemplo, con una meta intermedia en la bifurcación), ¿la forma del término de distancia deja de influir?
- ¿El experimento de forma lineal contra inversa (`notebooks/sem14_forma_R1.ipynb`) muestra diferencias con el tramo completo de d = 1 a d = 0?
- Cualquier cambio del planteamiento de la tarea se consulta con el asesor antes de adoptarlo.
