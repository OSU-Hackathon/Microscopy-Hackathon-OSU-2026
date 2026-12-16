import json, numpy as np, zfit as Z, time
rows = json.load(open('pats2/index.json')); O = np.array([1.2, 1.9])
for row in rows:
    pat = np.load(row['file'].replace('\\', '/'))
    t0 = time.time(); m = Z.measure(pat, row['mrad_px'], O)
    c, x, y, t = Z.fit_single(m, step=2.0)
    b = np.array(row['beam_crystal'])
    print("%s psi %.1f n %d noise %.0f  fit tau (%.0f, %.0f) |%.0f| t %d   truth b_xy*1e3 (%.0f, %.0f) |%.0f|  %.1fs" % (row['file'][-16:-4], np.degrees(m['psi']), len(m['I']), m['noise'], x, y, np.hypot(x, y), t, b[0]*1e3, b[1]*1e3, np.hypot(b[0], b[1])*1e3, time.time()-t0), flush=True)
