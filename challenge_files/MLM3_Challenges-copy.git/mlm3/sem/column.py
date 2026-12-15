"""
GeminiSEM 500 probe-forming column of the challenge harness: EDMORE's emtwin column (``sem_twin.emtwin_column``).

EDMORE's SEM twin traces rays through the GeminiSEM 500 column with emtwin. The column is in
``vendor/sem-twin/instruments/geminisem_500_column.yaml``: Schottky source, condenser, aperture strip, beam booster
(retarding in the gap below the pole piece) and Gemini objective. The twin computes the probe by wave optics. The
harness uses exactly that model, so its probes are those of the SEM twin
(``sem.TwinColumn({...})`` over the SmartSEM API).

The model is scaled to the real instrument:

* the measured convergence angle, 7.46 mrad with the 20 um aperture at 20 kV and WD 5 mm;
* the data-sheet resolution, 0.6 nm at 15 kV, which sets the source-image scale;
* probe currents on SmartSEM's AP_IPROBE scale, to which the detector calibration is tied;
* Cs 1.3 mm and Cc 1.6 mm at WD 5 mm (15 kV), with emtwin's dependence on high tension, condenser and WD.

Best probes: 0.47 nm at 30 kV, 0.57 nm at 15 kV, 0.8 nm at 5 kV, 1.2 nm at 2 kV and 1.4 nm at 1 kV.

``set_condenser`` of the harness is the twin's ``AP_TWIN_CONDENSER`` (0.3-30; 1.0 = 20 mT at 30 kV). The current
falls monotonically with the condenser on its operating branch, about 5-14 (``GeminiColumn.branch(kv)``). Outside
that branch the condenser forms a crossover near the aperture.

Other parts of the calibration used by the harness (in ``microscope.py``):

* field width = 1003.4 mm / magnification;
* dwell times and line overheads of the 16 scan rates, and the store resolutions;
* apertures, and detected electrons per incident electron (InLens 0.00264);
* WD against stage z (dWD/dz = -1.099, z_top 47.32 mm), stage speed and high-tension change time;
* stigmator response, residual astigmatism and drift.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import edmore

edmore.setup()
from sem_twin import emtwin_column as _ec  # noqa: E402

probe_kernel = _ec.probe_kernel
probe_diameters = _ec.probe_diameters
wavelength = _ec.wavelength

CAL = dict(
    apertures_um=[20.0, 7.0, 10.0, 15.0, 30.0, 60.0, 120.0],      # DP_APERTURE index -> AP_APERTURESIZE
    reference_aperture=0,                                         # 20 um: the aperture of the alpha measurement
    alpha_ref_mrad=7.45607, alpha_ref_kv=20.0, alpha_ref_wd_mm=5.0,
    energy_spread_eV=0.6,
    high_current_factor=4.0,
    booster_kv=8.0, booster_below_kv=20.0,
    eht_kv=(0.02, 30.0),
    condenser_range=_ec.COND_RANGE,
)
# focus shift per unit of relative objective excitation (mm), from emtwin (Gemini column, WD 5 mm)
_DZ_DEXC_MM = ((1.0, -16.2), (5.0, -8.2), (15.0, -10.4), (30.0, -11.6))


@lru_cache(maxsize=1)
def _column():
    from sem_twin.instrument import load_profile
    return _ec.EmtwinColumn(load_profile())


class GeminiColumn:
    """Probe parameters of the GeminiSEM 500 for a high tension, condenser excitation and aperture (EDMORE)."""

    def __init__(self):
        self.col = _column()

    def probe(self, kv, cond, aperture, high_current, wd_mm):
        """alpha (rad), source-image FWHM (m), current (A), Cs, Cc (m), wavelength (m), dz_dexc (m per unit)."""
        kv = max(float(kv), 0.1)
        p = dict(self.col.probe(kv, float(cond), int(aperture), bool(high_current), float(wd_mm) * 1e-3))
        p["dz_dexc"] = float(np.interp(kv, *zip(*_DZ_DEXC_MM))) * 1e-3
        return p

    def branch(self, kv):
        """Condenser range on which the current falls monotonically with the excitation."""
        return self.col.branch(round(float(kv), 3))

    def condenser_for_current(self, kv, aperture, high_current, current_A):
        """Condenser excitation (on the branch) that gives this probe current."""
        return self.col._cond_for(round(float(kv), 3), int(aperture), bool(high_current), float("%.4g" % current_A))
