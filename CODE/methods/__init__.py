"""Methods compared in the study. Each has a fidelity note FIDELITY_M#.md in this folder."""
from .tier_rule import A14TierRule, a14_target
from .greedy import GreedyMinDelay, GreedyMinDelayAll
from .reference import LocalOnly, NearestAUV
from .mcmf_variant import A2MCMF
from .lyapunov import LyapunovDPP
from .ddpg import A8DDPG

ALL = {"M1": LocalOnly, "M2": NearestAUV, "M3": GreedyMinDelay, "M3all": GreedyMinDelayAll, "M4": A14TierRule, "M5": A2MCMF,
       "M6": LyapunovDPP, "M7": A8DDPG}
