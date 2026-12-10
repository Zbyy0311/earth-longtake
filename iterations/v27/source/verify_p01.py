import json, numpy as np
from pathlib import Path

p = Path(r"E:\workspace\blender\longtake-sandbox\mengmengyuan-camera-v1\v27-scratch\V27_P01_camera_f841_1081.json")
d = json.loads(p.read_text(encoding="utf-8"))
fr = d["frames"]
print("declared:", {k: d[k] for k in ("fps", "lens_mm", "solved_frame_range_inclusive",
                                      "exact_v3_locked_from_frame", "exported_frame_range_inclusive")})
print("frames:", len(fr), "first/last:", fr[0]["frame"], fr[-1]["frame"])

F = np.array([x["frame"] for x in fr], float)
P = np.array([x["location"] for x in fr], float)
Q = np.array([x["quaternion_wxyz"] for x in fr], float)

def q2R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

R = [q2R(q) for q in Q]
dt = 1.0 / d["fps"]
V = np.diff(P, axis=0) / dt
speed = np.linalg.norm(V, axis=1)
acc = np.linalg.norm(np.diff(V, axis=0) / dt, axis=1)

ang = []
for i in range(1, len(R)):
    M = R[i-1].T @ R[i]
    c = np.clip((np.trace(M) - 1) / 2, -1, 1)
    ang.append(np.degrees(np.arccos(c)) * d["fps"])          # deg/s
ang = np.array(ang)
dang = np.diff(ang)
ang_frame = ang / d["fps"]                                    # deg per frame

def st(a, name):
    a = np.asarray(a)
    print(f"{name}: n={a.size} med={np.median(a):.4f} p95={np.percentile(a,95):.4f} max={a.max():.4f} "
          f"n>136={(a>136).sum()}")

st(acc, "acc m/s2")
st(np.abs(dang), "|dAng| deg/s")
st(ang_frame, "|dAng| deg/frame(==deg/s/60)")

# frames flagged
over = F[2:][acc > 136]
print("frames over 136:", over.tolist()[:10])
overa = F[2:][np.abs(dang) > 1.491]
print("frames over 1.491 deg/s:", overa.tolist()[:10])

# key rows
def row(f):
    i = int(np.searchsorted(F, f))
    if i >= len(F) or F[i] != f:
        return None
    v = speed[i-1] if i > 0 else float("nan")
    a = acc[i-2] if i >= 2 else float("nan")
    da = np.abs(dang[i-2]) if i >= 2 else float("nan")
    return dict(f=int(f), t=fr[i]["t"], film_n=fr[i]["film_n"],
                pos=[round(x, 2) for x in P[i]], speed=round(float(v), 2),
                acc=round(float(a), 2), dang=round(float(da), 3))

for f in (841, 842, 843, 900, 981, 1073, 1074, 1075, 1080, 1081, 1087, 1096):
    print(row(f))
