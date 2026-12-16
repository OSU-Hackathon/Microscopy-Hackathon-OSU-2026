import json, numpy as np, zfit as Z, time
rows = json.load(open('pats2/index.json')); O = np.array([1.2, 1.9])
by = {(round(r['a']*2)/2, round(r['b']*2)/2): r for r in rows}
print(sorted(by)[:3])
meas = {}
for k, r in by.items():
    meas[k] = Z.measure(np.load(r['file'].replace('\\', '/')), r['mrad_px'], O)
# truth zone: fit b_xy = b0 + Mt (a, b) linear over grid
K = sorted(by); X = np.array([[1, a, b] for a, b in K]); Y = np.array([by[k]['beam_crystal'][:2] for k in K]) * 1e3
coef = np.linalg.lstsq(X, Y, rcond=None)[0]; Mt = coef[1:].T
for (a0, b0) in [(-1, -1), (0, 0), (-1, 0), (0, -1), (-0.5, -0.5), (0, 0.5)]:
    keys = [(a0, b0), (a0 + 1, b0), (a0, b0 + 1)]
    ml = [meas[k] for k in keys]; tl = [by[k]['a'] for k in keys]; tl = [(by[k]['a'], by[k]['b']) for k in keys]
    t0 = time.time(); best = Z.fit_joint(ml, tl); r = Z.refine_joint(ml, tl, best[0])
    mv = Z.zone_move(r[1], r[2], r[3])
    tb = np.array(by[keys[0]]['beam_crystal'][:2]) * 1e3
    true_mv = -np.linalg.solve(Mt, tb)
    # misorientation after the move (truth, linear model)
    after = tb + Mt @ mv
    print("ref (%+.1f,%+.1f): fit tau0 (%.0f,%.0f) th %.0f fl %d t %.1f | truth (%.0f,%.0f)  move (%.2f,%.2f) true (%.2f,%.2f) -> residual %.1f mrad  [2nd best cost ratio %.2f]  %.0fs" % (
        a0, b0, r[1][0], r[1][1], r[2], r[3], r[4], tb[0], tb[1], mv[0], mv[1], true_mv[0], true_mv[1], np.hypot(*after), best[1][0] / best[0][0], time.time() - t0), flush=True)
print("truth M", np.round(Mt, 2))
