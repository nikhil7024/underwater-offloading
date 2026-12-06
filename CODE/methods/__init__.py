"""Methods compared in the study (STUDY_PLAN §3). Each has a fidelity note FIDELITY_M#.md in this folder."""
from .a14_rule import A14TierRule, a14_target
from .greedy import GreedyMinDelay, GreedyMinDelayAll
from .reference import LocalOnly, NearestAUV
from .a2_mcmf import A2MCMF
from .lyapunov import LyapunovDPP
from .ddpg_a8 import A8DDPG

ALL = {"M1": LocalOnly, "M2": NearestAUV, "M3": GreedyMinDelay, "M3all": GreedyMinDelayAll, "M4": A14TierRule, "M5": A2MCMF,
       "M6": LyapunovDPP, "M7": A8DDPG}
