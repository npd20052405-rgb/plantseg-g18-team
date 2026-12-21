"""Fixed G18 controls, selective-correction policy and registry."""
import numpy as np
from scipy.special import expit

THRESHOLDS = (.55,.65,.75,.85,1.)
PRIMARY = "R20"
NAMES = ("Equal Soft Voting E1","L0 global","L1 global","L1 tiled","L2 global","L2 tiled",
    "L2 global/tiled probability mean","A+B+L0 global mean","A+B+L1 tiled mean","A+B+L2 tiled mean",
    "Equal E1/L2 tiled mean","Equal E1/L2 global-tiled mean","Hard-gated L2 tiled substitution",
    "H0 disagreement","H0 union","H1 disagreement","H1 consensus conflict","H1 union","H2 union",
    "H3 union","CIER state-conditional H4 union","H4 disagreement","H4 consensus conflict","H4 uncapped",
    "H4 fixed threshold","H4 uncalibrated","H5 L1 union","H6 global-only union",
    "H7 direct segmentation","H7 selective union")
REGISTRY = {f"R{i:02}":name for i,name in enumerate(NAMES)}
SELECTIVE = dict(R13=("H0","D"),R14=("H0","U"),R15=("H1","D"),R16=("H1","C"),R17=("H1","U"),
    R18=("H2","U"),R19=("H3","U"),R20=("H4","U"),R21=("H4","D"),R22=("H4","C"),R23=("H4","U"),
    R24=("H4","U"),R25=("H4","U"),R26=("H5","U"),R27=("H6","U"),R29=("H7","U"))
PROTOCOLS = {"P":tuple(REGISTRY),"F-fixed":tuple(REGISTRY),
             "F-full":tuple(list(REGISTRY)[:13])+("R20",)}
LOCAL_REQUIREMENTS = dict(R01=("L0",),R02=("L1",),R03=("L1",),R04=("L2",),R05=("L2",),R06=("L2",),
    R07=("L0",),R08=("L1",),R09=("L2",),R10=("L2",),R11=("L2",),R12=("L2",))


def logit(p):
    p = np.clip(p,1e-6,1-1e-6)
    return (np.log(p)-np.log1p(-p)).astype(np.float32)


def repair(m,r,scope,tau,capped=True):
    gate = m[scope] & (r>tau)
    out = m["z0"].copy()
    confidence = np.minimum(r[gate],.95) if capped else r[gate]
    out[gate] = logit(np.where(m["h0"][gate],1-confidence,confidence))
    return out


def control(code,m,local):
    if code=="R00":
        return m["z0"]
    if code in {"R01","R02","R03","R04","R05"}:
        return local[{"R01":"L0g","R02":"L1g","R03":"L1t","R04":"L2g","R05":"L2t"}[code]]
    if code in {"R07","R08","R09"}:
        a = {"R07":"L0g","R08":"L1t","R09":"L2t"}[code]
        return logit((m["pa"]+m["pb"]+expit(local[a]))/3)
    if code=="R12":
        return np.where(m["U"]&((m["pt"]>=.5)!=m["h0"]),local["L2t"],m["z0"])
    mean = (m["pg"]+m["pt"])*.5
    return logit({"R06":mean,"R10":(m["p0"]+m["pt"])*.5,"R11":(m["p0"]+mean)*.5}[code])


def pick_policy(rows,baseline):
    valid = [r for r in rows if r["iou"]>=baseline["iou"]-1e-12 and r["loss"]<=baseline["loss"]+.01]
    if not valid:
        raise ValueError("Missing deterministic no-correction policy")
    return max(valid,key=lambda r:(r["dice"],r["tau"],-r["corrections"]))
