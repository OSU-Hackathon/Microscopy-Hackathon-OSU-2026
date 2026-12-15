"""
Training set for challenge 2.5 (tem_hrtem_surrogate): pairs of TEM images of the same spot, one from the twin's
fast meso model at 530 000x (the last magnification without atoms) and one at 660 000x (the first magnification
with atoms, the expensive level), written as NeXus NXem HDF5 files for upload to NOMAD.

Note on the atomic level: the TEM twin computes it with its own NumPy multislice (tem_twin3/multiscale, exit waves
of the real atomic structure of every particle, support and crystal; Kirkland potentials), not with abTEM. abTEM is
used only by the twin's optional full simulation (twin.fullsim). The files say so in /entry1/program.

    from mlm3.hrtem_dataset import generate
    index = generate("hrtem_training", samples=None, variants=3, positions=4, seed=2026)

Every file holds one pair and everything needed to reproduce it:
  - the specimen: example name and description, type, the full specimen specification (JSON) incl. its seed, the
    position and the stage tilt, the particle(s) in the field (material, shape, size, orientation);
  - the imaging conditions: high tension, Cs, Cc, energy spread, convergence semi-angle, defocus, magnification,
    field of view, pixel size, camera size, dose of the input, level of detail of each image;
  - the images: the noisy meso input, its noise-free version, and the noise-free atomic target.

Runs resume: existing files are skipped. One pair takes 10 s - 3 min and up to 6 GB (large particles); use 16 GB.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import math
import time
from pathlib import Path

import numpy as np

from . import edmore
from . import hrtem

edmore.setup()
from tem_twin3 import multiscale as ms  # noqa: E402

PROGRAM = ("EDMORE TEM twin, multiscale engine (tem_twin3.multiscale): meso model below 660 kx, own NumPy "
           "multislice (Kirkland potentials) at the atomic level; not abTEM")


def _tem(spec, kv, cs_mm, defocus_nm):
    t = ms.VirtualTEM(ms.build(spec), kv=kv, Cs_mm=cs_mm, alpha_mrad=hrtem.ALPHA_MRAD, Cc_mm=hrtem.CC_MM,
                      dE_eV=hrtem.DE_EV)
    t.defocus_nm = t.scherzer() if defocus_nm is None else defocus_nm
    return t


def _position(t, rng, field_nm, radius_nm=3000.0, tries=40):
    """A particle centre (slightly off centre) if the specimen has particles, else a point with specimen."""
    sp = t.specimen
    ps = [p for p in (sp.truth(-radius_nm, -radius_nm, radius_nm, radius_nm).get("particles") or [])
          if 3.0 <= p["equivalent_diameter_nm"] <= 80.0 and math.hypot(p["x_nm"], p["y_nm"]) <= radius_nm]
    if ps:
        p = ps[int(rng.integers(len(ps)))]
        j = rng.uniform(-0.15, 0.15, 2) * field_nm
        return float(p["x_nm"] + j[0]), float(p["y_nm"] + j[1])
    for _ in range(tries):
        r, th = radius_nm * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
        x, y = r * math.cos(th), r * math.sin(th)
        t.move_to(x, y)
        im = t.image(n=128, field_nm=hrtem.FIELD_NM[hrtem.INPUT_MAG], lod="meso")["image"]
        if abs(float(im.mean()) - 1.0) > 0.01 or float(im.std()) > 0.01:
            return x, y
    return x, y


def _particles_in_field(t, x, y, field_nm):
    h = field_nm / 2
    out = []
    for p in (t.specimen.truth(x - h, y - h, x + h, y + h).get("particles") or []):
        out.append({k: p[k] for k in ("material", "shape", "size_nm", "x_nm", "y_nm", "equivalent_diameter_nm",
                                       "beam_direction_uvw", "euler_bunge_deg") if k in p})
    return out


def _json(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v) if isinstance(v, np.floating) else str(v))


def write_nxem(path, pair):
    """One pair as a NeXus NXem file (HDF5). Layout:

    /entry1                      NXentry   definition = NXem, program, start_time, experiment_description
      sample                     NXsample  name, description, type, specification (JSON), seed, position, tilt,
                                           particles_in_field (JSON)
      em_lab                     NXinstrument
        ebeam_column             NXebeam_column  electron_source (voltage), aberration_correction / aberrations
                                                 (Cs, Cc), energy spread, convergence semi-angle
        optics                   NXoptical_system_em  defocus, magnification (input and target), camera length n/a
        detector                 NXdetector  camera pixels
      measurement/event1         NXem_event_data
        image_input              NXdata  noisy meso image at 530 kx (counts per dose), axes x, y (nm)
        image_input_noise_free   NXdata  the same without shot noise
        image_target             NXdata  noise-free atomic image at 660 kx (same centre), axes x, y (nm)
    """
    import h5py
    m = pair["meta"]
    with h5py.File(path, "w") as f:
        f.attrs["default"] = "entry1"
        f.attrs["NX_class"] = "NXroot"
        f.attrs["creator"] = "MLM3_Challenges mlm3.hrtem_dataset"
        e = f.create_group("entry1"); e.attrs["NX_class"] = "NXentry"; e.attrs["default"] = "measurement"
        e["definition"] = "NXem"
        e["program"] = PROGRAM
        e["start_time"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        e["experiment_description"] = (
            "Simulated TEM image pair of the same spot for ML in Microscopy Hackathon 3, challenge 2.5: input = "
            "meso-model image at %d x (with shot noise), target = atomic-level image at %d x (noise free). Sample: %s."
            % (m["input_mag"], m["target_mag"], m["sample_description"]))
        s = e.create_group("sample"); s.attrs["NX_class"] = "NXsample"
        s["name"] = m["sample"]
        s["description"] = m["sample_description"]
        s["type"] = m["sample_type"]
        s["specification"] = _json(m["specification"])
        s["seed"] = int(m["specimen_seed"])
        s["variant"] = int(m["variant"])
        for k, v, u in (("position_x", m["x_nm"], "nm"), ("position_y", m["y_nm"], "nm"),
                        ("tilt_alpha", m["tilt_deg"][0], "deg"), ("tilt_beta", m["tilt_deg"][1], "deg")):
            s[k] = v; s[k].attrs["units"] = u
        s["particles_in_field"] = _json(m["particles_in_field"])
        lab = e.create_group("em_lab"); lab.attrs["NX_class"] = "NXinstrument"
        lab["instrument_name"] = "TEM twin (300 kV profile), EDMORE"
        col = lab.create_group("ebeam_column"); col.attrs["NX_class"] = "NXebeam_column"
        src = col.create_group("electron_source"); src.attrs["NX_class"] = "NXsource"
        src["voltage"] = m["kv"] * 1e3; src["voltage"].attrs["units"] = "V"
        src["energy_spread"] = m["dE_eV"]; src["energy_spread"].attrs["units"] = "eV"
        ab = col.create_group("aberrations"); ab.attrs["NX_class"] = "NXaberration_model"
        ab["c_3_spherical"] = m["cs_mm"] * 1e-3; ab["c_3_spherical"].attrs["units"] = "m"
        ab["c_c_chromatic"] = m["cc_mm"] * 1e-3; ab["c_c_chromatic"].attrs["units"] = "m"
        col["convergence_semi_angle"] = m["alpha_mrad"] * 1e-3; col["convergence_semi_angle"].attrs["units"] = "rad"
        op = lab.create_group("optics"); op.attrs["NX_class"] = "NXoptical_system_em"
        op["defocus"] = m["defocus_nm"] * 1e-9; op["defocus"].attrs["units"] = "m"
        op["defocus_relative_to_scherzer"] = m["defocus_offset_nm"] * 1e-9
        op["defocus_relative_to_scherzer"].attrs["units"] = "m"
        op["magnification_input"] = m["input_mag"]
        op["magnification_target"] = m["target_mag"]
        det = lab.create_group("detector"); det.attrs["NX_class"] = "NXdetector"
        det["camera_pixels"] = m["n"]
        meas = e.create_group("measurement"); meas.attrs["NX_class"] = "NXem_msr"
        ev = meas.create_group("event1"); ev.attrs["NX_class"] = "NXem_event_data"; ev.attrs["default"] = "image_target"
        for name, img, mag, lod, dose in (("image_input", pair["input"], m["input_mag"], "meso", m["dose_e_per_A2"]),
                                         ("image_input_noise_free", pair["input_clean"], m["input_mag"], "meso", None),
                                         ("image_target", pair["target"], m["target_mag"], "atomic", None)):
            g = ev.create_group(name); g.attrs["NX_class"] = "NXdata"
            g.attrs["signal"] = "intensity"; g.attrs["axes"] = ["axis_y", "axis_x"]
            d = g.create_dataset("intensity", data=np.asarray(img, np.float32), compression="gzip", compression_opts=4)
            d.attrs["long_name"] = "relative intensity (1 = vacuum)" + (", shot noise at %g e/A^2" % dose if dose else "")
            fov = hrtem.FIELD_NM[mag]; n = img.shape[0]
            ax = (np.arange(n) - n / 2 + 0.5) * fov / n
            g["axis_x"] = (ax + m["x_nm"]).astype(np.float32); g["axis_x"].attrs["units"] = "nm"
            g["axis_y"] = (ax + m["y_nm"]).astype(np.float32); g["axis_y"].attrs["units"] = "nm"
            g["magnification"] = mag
            g["field_of_view"] = fov; g["field_of_view"].attrs["units"] = "nm"
            g["pixel_size"] = fov / n; g["pixel_size"].attrs["units"] = "nm"
            g["level_of_detail"] = lod
            if dose:
                g["dose"] = dose; g["dose"].attrs["units"] = "e/angstrom^2"
            g["title"] = "%s, %s, %d x, %s level" % (m["sample"], name, mag, lod)


def generate(out_dir="hrtem_training", samples=None, variants=3, positions=4, seed=2026, n=hrtem.N,
             defocus_offsets_nm=(-20.0, 20.0), tilt_deg=3.0, dose_range=(50.0, 1000.0), kv=hrtem.KV,
             cs_mm=hrtem.CS_MM, log=print):
    """Write variants x positions pairs per sample (and an index.json). ``samples``: names of the twin's multiscale
    examples (default: all 16). A variant is the same kind of specimen with another seed (other particles, other
    grains); each pair has its own position, a defocus around Scherzer, a stage tilt up to ``tilt_deg`` and a dose
    drawn log-uniformly in ``dose_range``. Reproducible for a given ``seed``."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    samples = list(samples or ms.EXAMPLES)
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    done = {r["file"] for r in index}
    fi, ft = hrtem.FIELD_NM[hrtem.INPUT_MAG], hrtem.FIELD_NM[hrtem.TARGET_MAG]
    for si, name in enumerate(samples):
        base = ms.EXAMPLES[name]
        for v in range(int(variants)):
            spec = copy.deepcopy(base)
            spec["seed"] = int(base.get("seed", 0)) + 1000 * v + 7919 * int(seed)
            rng = np.random.default_rng([int(seed), si, v])
            t = None
            for j in range(int(positions)):
                fn = "%s_v%d_p%d.nxs" % (name, v, j)
                dfo = float(rng.uniform(*defocus_offsets_nm))
                tilt = (float(rng.uniform(-tilt_deg, tilt_deg)), float(rng.uniform(-tilt_deg, tilt_deg)))
                dose = float(math.exp(rng.uniform(math.log(dose_range[0]), math.log(dose_range[1]))))
                nseed = int(rng.integers(2 ** 31))
                if t is None:
                    t = _tem(spec, kv, cs_mm, None)
                x, y = _position(t, rng, ft)
                if fn in done:
                    continue
                t0 = time.time()
                t.defocus_nm = t.scherzer() + dfo
                t.tilt_to(*tilt)
                t.move_to(x, y)
                a = t.image(n=n, field_nm=fi, dose=dose, seed=nseed, lod="meso")
                b = t.image(n=n, field_nm=ft, lod="atomic")
                meta = dict(sample=name, sample_description=base.get("name", name), sample_type=base.get("type", ""),
                            specification=spec, specimen_seed=spec["seed"], variant=v, x_nm=x, y_nm=y,
                            tilt_deg=list(tilt), kv=kv, cs_mm=cs_mm, cc_mm=hrtem.CC_MM, dE_eV=hrtem.DE_EV,
                            alpha_mrad=hrtem.ALPHA_MRAD, defocus_nm=t.defocus_nm, defocus_offset_nm=dfo,
                            input_mag=hrtem.INPUT_MAG, target_mag=hrtem.TARGET_MAG, n=n, dose_e_per_A2=dose,
                            particles_in_field=_particles_in_field(t, x, y, ft))
                pair = dict(input=a["image_noisy"], input_clean=a["image"], target=b["image"], meta=meta)
                write_nxem(out / fn, pair)
                rec = dict(file=fn, sample=name, type=meta["sample_type"], variant=v, position=j, x_nm=round(x, 2),
                           y_nm=round(y, 2), defocus_nm=round(t.defocus_nm, 2), tilt_deg=[round(a_, 3) for a_ in tilt],
                           dose_e_per_A2=round(dose, 1), particles=len(meta["particles_in_field"]),
                           seconds=round(time.time() - t0, 1))
                index.append(rec); done.add(fn)
                index_path.write_text(json.dumps(index, indent=1))
                log("%-40s %5.1f s  defocus %6.1f nm  tilt %5.2f/%5.2f deg  dose %6.0f e/A^2  %d particle(s)" % (
                    fn, rec["seconds"], rec["defocus_nm"], tilt[0], tilt[1], dose, rec["particles"]))
            del t
    return index


def read_nxem(path):
    """(input, input_noise_free, target, metadata dict) from one file."""
    import h5py
    with h5py.File(path, "r") as f:
        ev = f["entry1/measurement/event1"]
        s = f["entry1/sample"]
        meta = dict(sample=s["name"][()].decode(), description=s["description"][()].decode(),
                    type=s["type"][()].decode(), specification=json.loads(s["specification"][()]),
                    particles_in_field=json.loads(s["particles_in_field"][()]),
                    position_nm=(float(s["position_x"][()]), float(s["position_y"][()])),
                    tilt_deg=(float(s["tilt_alpha"][()]), float(s["tilt_beta"][()])),
                    defocus_m=float(f["entry1/em_lab/optics/defocus"][()]),
                    voltage_V=float(f["entry1/em_lab/ebeam_column/electron_source/voltage"][()]),
                    dose=float(ev["image_input/dose"][()]), program=f["entry1/program"][()].decode())
        return (ev["image_input/intensity"][()], ev["image_input_noise_free/intensity"][()],
                ev["image_target/intensity"][()], meta)
