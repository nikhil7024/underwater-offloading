"""Study simulator (STUDY_PLAN §4). Physics from CODE/models only.

    from sim import load_config, generate, run, Assignment, Method
    cfg = load_config("CODE/experiments/default_M.json")
    res = run(cfg, generate(cfg, seed=1000), MyMethod())
    print(res.summary()); res.save("RESULTS/S1/MyMethod/seed1000")
"""
from .config import DEFAULTS, load_config
from .engine import SimResult, Simulator, run
from .interface import Assignment, Method, StagePlan, State, TaskView
from .scenario import Scenario, explicit, generate, zmap
