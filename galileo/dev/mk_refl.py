import sys, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"C:\Users\galil\OneDrive\Documents\DOCUMENTS\Microscopy_3_Hackathon\galileo")
import twin_env; twin_env.setup()
import numpy as np
from tem_twin3.multiscale import beams, materials as M
mat = M.material("MgO")
rs = beams.ReflectionSet(mat, 200)
print(len(rs), mat.structure.A)
k = rs.g <= 10.5
tab = dict(A=np.asarray(mat.structure.A).tolist(), hkl=rs.hkl[k].astype(int).tolist(), q=np.abs(rs.q[k]).round(5).tolist())
json.dump(tab, open("refl_MgO.json", "w"))
for h, g, q in list(zip(rs.hkl[k], rs.g[k], np.abs(rs.q[k])))[:12]: print(h, round(g,3), round(q,4))
print(k.sum())
