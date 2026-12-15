"""Planning only. Defaults are illustrative assumptions, never measured results."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

cfg = json.loads(Path(__file__).with_name("design.json").read_text(encoding="utf-8-sig"))
p = argparse.ArgumentParser()
p.add_argument("--q", type=float, default=.20)
p.add_argument("--deff", type=float, default=1.5)
p.add_argument("--sd", type=float, default=.008)
a = p.parse_args()
if not (0 <= a.q <= 1 and 1 <= a.deff < math.inf and 0 <= a.sd <= 2):
    p.error("expected q in [0,1], finite deff >= 1, sd in [0,2]")
z = NormalDist().inv_cdf
critical = z(1-cfg["alpha"]/(2*cfg["primary_contrasts"]))
factor = ((critical+z(cfg["target_power"]))/cfg["margin"])**2
def plan(raw, bounds, unit):
    requested = max(bounds[0], math.ceil(raw/unit)*unit)
    return requested, min(requested,bounds[1])
nr,n = plan(factor*a.q*a.deff,cfg["primary_n_bounds"],1000)
kr,k = plan(1.15*factor*a.sd**2,cfg["seed_bounds"],1)
l,t = len(cfg["lengths"]),len(cfg["steps"])
print(json.dumps(dict(assumptions=vars(a), requested_n=nr,n=n,requested_k=kr,k=k,
    capped=nr>n or kr>k, normal_halfwidth_A_pp=100*critical*math.sqrt(a.q*a.deff/n),
    normal_halfwidth_C_pp=100*critical*a.sd/math.sqrt(k),
    formal_predictions=l*(n+k*t*cfg["replication_n"]),
    pilot_predictions=l*t*len(cfg["pilot_seeds"])*cfg["pilot_n"]),indent=2))
