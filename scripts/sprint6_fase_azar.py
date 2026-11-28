"""Sprint 6: ¿mejora a PPO entrenar con la fase inicial del pulso al azar?

Experimento (un solo cambio frente a los Sprints 3–4):
  - Control (ya existe): PPO sin_fase entrenado en R3 con la fase inicial fija
    (experiments/pilot/sin_fase_R3_s{0,1,2}).
  - Tratamiento (nuevo): el mismo PPO, mismas semillas (1000–1002), mismos 300 000 pasos y
    mismos hiperparámetros, pero cada episodio de ENTRENAMIENTO empieza en una fase del pulso al azar.
  - Evaluación: las 6 políticas en R1–R4 con las semillas de ajuste 5000–5019 y el entorno
    v0.2 sin cambios (fase fija), así que ambos grupos enfrentan exactamente los mismos episodios.

Criterio fijado antes de correr: la fase al azar mejora el modelo si baja la brecha R3→R4 en
al menos 0.02 (media de 3 folds) sin perder más de 0.01 de η en R3.
Evaluación secundaria (no decide): las mismas políticas en episodios que empiezan en una fase al azar.

Uso:
  python scripts/sprint6_fase_azar.py                 # entrena (3 en paralelo, ~20–25 min) y evalúa
  python scripts/sprint6_fase_azar.py --solo-evaluar  # si ya entrenó
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from nanoswarm.agents.ppo_sb3 import TRAIN_SEED_BASE, CurveCallback, PPOConfig, evaluate_runs
from nanoswarm.envs.features import FeatureSet
from nanoswarm.evaluation import episode_seeds, make_env
from nanoswarm.variants import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
CONJUNTO, NIVEL_ENTRENAMIENTO = "sin_fase", "R3"
# Semillas escritas tal cual se usan
SEMILLAS_PPO = {0: 1000, 1: 1001, 2: 1002}  # carpeta s0, s1, s2 → semilla de PPO (red y exploración); las de los Sprints 3–4
SEMILLAS = list(SEMILLAS_PPO)               # índices de carpeta, como en experiments/pilot
SEMILLAS_EVAL = list(range(5000, 5020))     # episodios de ajuste 5000–5019 para decidir; las de reporte (9000–9029) no se tocan
# La fase inicial al azar se sortea con el generador del entorno, que fija la semilla de cada episodio
assert all(TRAIN_SEED_BASE + i == s for i, s in SEMILLAS_PPO.items())   # coinciden con las de experiments/pilot
assert SEMILLAS_EVAL == episode_seeds("ajuste")
NIVELES = ["R1", "R2", "R3", "R4"]
CONTROL = ROOT / "experiments" / "pilot"
UMBRAL_R4, CAIDA_MAX_R3 = 0.02, 0.01


class FaseInicialAlAzar(gym.Wrapper):
    """Cada episodio empieza en un instante al azar del ciclo del pulso (solo para entrenar).

    Usa el generador del propio entorno, así que es reproducible con la semilla de PPO.
    En R1 y R2 no tiene efecto: el flujo no depende del tiempo.
    """

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        base = self.env.unwrapped
        base.time = float(base.np_random.uniform(0.0, base.physics.pulse_period))
        return obs, info


def entrenar(args):
    semilla, carpeta, pasos = args
    torch.set_num_threads(1)
    cfg = replace(PPOConfig(), timesteps=pasos)
    variante = VARIANTS[cfg.env_variant]
    venv = VecNormalize(DummyVecEnv([lambda: FeatureSet(FaseInicialAlAzar(make_env(variante, NIVEL_ENTRENAMIENTO)), CONJUNTO)
                                     for _ in range(cfg.n_envs)]), norm_obs=True, norm_reward=False, clip_obs=10.0)
    modelo = PPO("MlpPolicy", venv, learning_rate=cfg.learning_rate, n_steps=cfg.n_steps, batch_size=cfg.batch_size,
                 n_epochs=cfg.n_epochs, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, ent_coef=cfg.ent_coef,
                 seed=SEMILLAS_PPO[semilla], verbose=0, device="cpu")
    curva, t0 = CurveCallback(), time.time()
    modelo.learn(total_timesteps=cfg.timesteps, callback=curva)
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    modelo.save(carpeta / "model.zip")
    np.savez(carpeta / "obs_rms.npz", mean=venv.obs_rms.mean, var=venv.obs_rms.var)
    np.savetxt(carpeta / "curve.csv", np.array(curva.rows), delimiter=",", header="timestep,eta", comments="")
    meta = {"feature_set": CONJUNTO, "condition": NIVEL_ENTRENAMIENTO, "seed": semilla,
            "train_seed": SEMILLAS_PPO[semilla], "fase_inicial": "azar",
            "train_seconds": time.time() - t0, "config": asdict(cfg)}
    (carpeta / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return carpeta.name, meta["train_seconds"] / 60


def _eval_fase_azar(tarea):
    run, nivel, semillas = tarea
    torch.set_num_threads(1)
    from nanoswarm.agents.ppo_sb3 import FrozenPolicy
    from nanoswarm.utils.rollout import run_episode

    politica = FrozenPolicy(run)
    meta = politica.meta
    env = FeatureSet(FaseInicialAlAzar(make_env(VARIANTS[meta["config"]["env_variant"]], nivel)), meta["feature_set"])
    return [{"train_seed": meta["seed"], "condition": nivel, **run_episode(env, politica, s)} for s in semillas]


def evaluar_fase_azar(runs, niveles=NIVELES, semillas=SEMILLAS_EVAL):
    """Evaluación secundaria: cada episodio empieza en una fase al azar (la misma para todas las políticas)."""
    tareas = [(str(r), n, list(semillas)) for r in runs for n in niveles]
    with ProcessPoolExecutor() as pool:
        return pd.DataFrame([f for filas in pool.map(_eval_fase_azar, tareas) for f in filas])


def resumen(df):
    eta = df.groupby(["grupo", "train_seed", "condition"])["eta"].mean().unstack("condition")[NIVELES]
    brecha = eta.rsub(eta["R3"], axis=0).drop(columns="R3")
    brecha["media"] = brecha.mean(axis=1)
    por_fold = eta.join(brecha.add_prefix("brecha "))
    return por_fold, por_fold.groupby("grupo").agg(["mean", "std"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--solo-evaluar", action="store_true")
    p.add_argument("--pasos", type=int, default=PPOConfig().timesteps)
    p.add_argument("--salida", default=str(ROOT / "experiments" / "sprint6" / "fase_azar"))
    a = p.parse_args()
    salida = Path(a.salida)
    nuevos = [salida / f"{CONJUNTO}_{NIVEL_ENTRENAMIENTO}_s{s}" for s in SEMILLAS]

    if not a.solo_evaluar:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=len(SEMILLAS)) as pool:
            for nombre, minutos in pool.map(entrenar, [(s, str(c), a.pasos) for s, c in zip(SEMILLAS, nuevos)]):
                print(f"entrenado {nombre} en {minutos:.1f} min")
        print(f"entrenamiento total: {(time.time() - t0) / 60:.1f} min")

    control = [CONTROL / f"{CONJUNTO}_{NIVEL_ENTRENAMIENTO}_s{s}" for s in SEMILLAS]
    df = evaluate_runs(control + nuevos, NIVELES, SEMILLAS_EVAL)
    df["grupo"] = np.repeat(["fase fija"] * len(control) + ["fase al azar"] * len(nuevos), len(NIVELES) * len(SEMILLAS_EVAL))
    salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida / "episodios_evaluacion.csv", index=False)

    por_fold, tabla = resumen(df)
    por_fold.round(3).to_csv(salida / "resumen_por_fold.csv")
    tabla.round(4).to_csv(salida / "resumen.csv")
    pd.set_option("display.width", 200)
    print("\nη y brecha por fold:\n", por_fold.round(3).to_string())
    print("\nMedia y desviación entre folds:\n", tabla.round(3).to_string())

    m = tabla.xs("mean", axis=1, level=1)
    baja_r4 = m.loc["fase fija", "brecha R4"] - m.loc["fase al azar", "brecha R4"]
    caida_r3 = m.loc["fase fija", "R3"] - m.loc["fase al azar", "R3"]
    cumple = baja_r4 >= UMBRAL_R4 and caida_r3 <= CAIDA_MAX_R3
    print(f"\nBrecha R3→R4: {m.loc['fase fija', 'brecha R4']:.3f} (fija) → {m.loc['fase al azar', 'brecha R4']:.3f} (azar); "
          f"baja {baja_r4:+.3f} (mínimo {UMBRAL_R4})")
    print(f"η en R3: cae {caida_r3:+.3f} (máximo {CAIDA_MAX_R3})")
    print("Veredicto:", "la fase al azar MEJORA el modelo" if cumple else "la fase al azar NO cumple el criterio")

    # Evaluación secundaria (no decide): episodios que empiezan en una fase al azar
    df2 = evaluar_fase_azar(control + nuevos)
    df2["grupo"] = np.repeat(["fase fija"] * len(control) + ["fase al azar"] * len(nuevos), len(NIVELES) * len(SEMILLAS_EVAL))
    df2.to_csv(salida / "episodios_evaluacion_fase_azar.csv", index=False)
    _, tabla2 = resumen(df2)
    tabla2.round(4).to_csv(salida / "resumen_eval_fase_azar.csv")
    print("\nEvaluación secundaria con fase al azar:\n", tabla2.round(3).to_string())


if __name__ == "__main__":
    main()
