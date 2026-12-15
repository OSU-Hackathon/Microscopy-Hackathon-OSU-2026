"""
Training patches of challenge 2.5 as NeXus files (NXem, https://manual.nexusformat.org/classes/applications/NXem.html).

One file per patch of 256 x 256 px of a 1024 x 1024 frame at 660 000x (pixel 0.0874 nm): the twin's multislice image of
the patch (the target) and everything its mesoscale model uses for the fast image of the same patch. The layout follows
EDMORE's NXem export of acquired images (tem_twin3/nexus_export.py), written with h5py:

    /entry1                              NXentry     definition = NXem, program, start time
      sample                             NXsample    is_simulation, name, atom_types, description (specimen spec JSON)
      measurement                        NXem_measurement
        instrument                       NXem_instrument    name, ebeam_column (voltage), optics (NXem_optical_system:
                                                            magnification, defocus, field of view, convergence)
        event1                           NXem_event_data
          image1/image_2d                NXdata      real: multislice image of the patch (target), axes in nm
          image2/image_2d                NXdata      real: mesoscale image of the patch (the twin's fast image)
      mesoscale_input                    NXcollection   what the mesoscale model uses (hrtem_desc.patch_input):
        exit_wave                        NXdata      real, imag (window_n x window_n), axes in nm (rows towards -y)
        incoherent_intensity             NXdata      real (optional): unresolved beams, added after the lens
        projected_thickness              NXdata      real (256 x 256, nm)
        class_map, instance_map          NXdata      real (256 x 256), class names as attribute
        objects                          string      JSON: particles, grains, defects in the patch + 10 nm margin
        particles                        NXcollection   the particles as arrays (id, material, shape, x_nm, y_nm,
                                                        equivalent_diameter_nm, orientation_matrix, euler_bunge_deg,
                                                        beam_direction_uvw, size_nm JSON)
        optics                           string      JSON: the twin's optics dict of the computation
        height_gradient                  float[2]    specimen tilt: defocus change per nm across the window
      patch                              NXcollection   frame_id, i0, j0, size, centre_x_nm, centre_y_nm, px_nm,
                                                        frame (JSON: frame geometry, sample, optics), timing (JSON)

    from mlm3.hrtem_nxs import read_patch
    p = read_patch("MgO_cubes_on_lacey_stwin_f000_300kV_p1_2.nxs")
    p["atomic"], p["meso_image"], p["wave"]["psi"], p["maps"]["thickness_nm"], p["objects"]["particles"]

read_patch returns the same dict as hrtem_desc.patch_input(..., atomic=True), plus "frame" and "timing".

The training set is in the NOMAD repository of HU Berlin, one folder per specimen type (NOMAD_FILES, e.g.
NOMAD_FILES + "/FeOx_core_shell"). File names: <frame_id>_p<i0>_<j0>.nxs, frame_id = <sample>_s<seed>_f<frame>_<kV>kV,
i0 / j0 the patch's first row / column in the 1024 x 1024 frame. download(url, path) fetches one file by its direct
link (copied from the NOMAD file browser).
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np

CLASS_NAMES = ["vacuum / hole", "support film", "particle", "grid", "crystal", "interface / glue", "grain boundary",
               "defect"]
PROGRAM = "MLM3 challenge 2.5 training data (EDMORE TEM twin, multiscale engine)"


def _group(parent, name, nx_class):
    g = parent.create_group(name)
    g.attrs["NX_class"] = nx_class
    return g


def _image(parent, name, arr, px_nm, cx, cy, long_name, title):
    """NXdata with real (n_j x n_i) and axes in specimen nm (rows towards -y)."""
    g = _group(parent, name, "NXdata")
    g.attrs["signal"] = "real"
    g.attrs["axes"] = ["axis_j", "axis_i"]
    g.attrs["axis_j_indices"] = np.uint32(0)
    g.attrs["axis_i_indices"] = np.uint32(1)
    g.create_dataset("title", data=title)
    d = g.create_dataset("real", data=arr, compression="gzip", compression_opts=4, shuffle=True)
    d.attrs["long_name"] = long_name
    n_j, n_i = arr.shape
    xi = (np.arange(n_i) - (n_i - 1) / 2) * px_nm + cx
    yj = ((n_j - 1) / 2 - np.arange(n_j)) * px_nm + cy
    for k, v, lab in (("axis_i", xi, "specimen x (nm)"), ("axis_j", yj, "specimen y (nm)")):
        a = g.create_dataset(k, data=v.astype(np.float64))
        a.attrs["units"] = "nm"
        a.attrs["long_name"] = lab
    return g


def _atom_types(objects, spec):
    import re
    names = set()
    for p in objects.get("particles") or []:
        names.add(str(p.get("material", "")))
    names.update(re.findall(r'"(?:material|mat|support_material|shell)"\s*:\s*"([^"]+)"', json.dumps(spec)))
    els = set()
    for n in names:
        els.update(re.findall(r"[A-Z][a-z]?", n))
    return ", ".join(sorted(els)) or "unknown"


def write_patch(path, pin, desc, frame_id, timing=None):
    """Write one patch (hrtem_desc.patch_input(desc, ..., atomic=True)) of the frame described by desc."""
    import h5py
    P, o, fr = pin["patch"], desc["optics"], desc["frame"]
    with h5py.File(path, "w") as h:
        h.attrs["default"] = "entry1"
        h.attrs["NX_class"] = "NXroot"
        h.attrs["creator"] = PROGRAM
        e = _group(h, "entry1", "NXentry")
        e.attrs["default"] = "measurement"
        e.create_dataset("definition", data="NXem")
        e.create_dataset("start_time", data=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        e.create_dataset("experiment_alias", data="%s %s patch %d,%d" % (desc["sample"], frame_id, P["i0"], P["j0"]))
        e.create_dataset("experiment_description", data="Simulated: EDMORE TEM twin (multiscale engine). Target: "
                         "multislice image of the patch; inputs: the mesoscale model's exit wave, maps and objects.")
        pr = _group(_group(e, "profiling", "NXcs_profiling"), "program1", "NXprogram")
        pr.create_dataset("program", data=PROGRAM)
        s = _group(e, "sample", "NXsample")
        s.create_dataset("is_simulation", data=True)
        s.create_dataset("name", data=str(desc["sample"]))
        s.create_dataset("atom_types", data=_atom_types(pin["objects"], desc["spec"]))
        s.create_dataset("description", data=json.dumps(desc["spec"]))
        m = _group(e, "measurement", "NXem_measurement")
        ins = _group(m, "instrument", "NXem_instrument")
        ins.create_dataset("name", data="EDMORE TEM twin (Titan 300 profile), multiscale engine")
        col = _group(ins, "ebeam_column", "NXebeam_column")
        src = _group(col, "electron_source", "NXsource")
        v = src.create_dataset("voltage", data=float(o["kv"]) * 1e3)
        v.attrs["units"] = "V"
        op = _group(ins, "optics", "NXem_optical_system")
        for k, val, u in (("magnification", 660000.0, None), ("defocus", float(o["defocus_nm"]), "nm"),
                          ("field_of_view", float(P["size"] * P["px_nm"]), "nm"),
                          ("semi_convergence_angle", float(o["alpha_mrad"]), "mrad")):
            d = op.create_dataset(k, data=val)
            if u:
                d.attrs["units"] = u
        ab = _group(op, "aberrations", "NXcollection")
        for k, val, u in (("cs", o["cs_mm"], "mm"), ("cc", o["cc_mm"], "mm"), ("energy_spread", o["dE_eV"], "eV")):
            ab.create_dataset(k, data=float(val)).attrs["units"] = u
        ev = _group(m, "event1", "NXem_event_data")
        cx, cy, px = P["x_nm"], P["y_nm"], P["px_nm"]
        for k, (key, lab) in enumerate((("atomic", "multislice image (target)"), ("meso_image", "mesoscale image")), 1):
            im = _group(ev, "image%d" % k, "NXimage")
            _image(im, "image_2d", np.asarray(pin[key], np.float32), px, cx, cy,
                   "intensity relative to vacuum", "%s · %s" % (lab, desc["sample"]))
        mi = _group(e, "mesoscale_input", "NXcollection")
        wv = pin["wave"]
        g = _group(mi, "exit_wave", "NXdata")
        g.attrs["signal"] = "real"
        g.attrs["auxiliary_signals"] = ["imag"]
        g.attrs["axes"] = ["axis_j", "axis_i"]
        psi = np.asarray(wv["psi"])
        for k in ("real", "imag"):
            g.create_dataset(k, data=getattr(psi, k).astype(np.float32), compression="gzip", compression_opts=4,
                             shuffle=True)
        nw, d = wv["window_n"], wv["window_px_nm"]
        c = (np.arange(nw) - (nw - 1) / 2) * d
        g.create_dataset("axis_i", data=(c + cx).astype(np.float64)).attrs["units"] = "nm"
        g.create_dataset("axis_j", data=(cy - c).astype(np.float64)).attrs["units"] = "nm"
        g.attrs["window_px_nm"] = d
        g.attrs["rows"] = "towards -y"
        if wv.get("incoherent") is not None:
            _image(mi, "incoherent_intensity", np.asarray(wv["incoherent"], np.float32), d, cx, cy,
                   "incoherent intensity (added after the lens)", "unresolved diffracted beams")
        _image(mi, "projected_thickness", pin["maps"]["thickness_nm"].astype(np.float32), px, cx, cy,
               "projected thickness (nm)", "projected thickness")
        cm = _image(mi, "class_map", pin["maps"]["cls"].astype(np.uint8), px, cx, cy, "class", "class map")
        cm.attrs["class_names"] = CLASS_NAMES
        _image(mi, "instance_map", pin["maps"]["instance"].astype(np.int32), px, cx, cy, "object id", "instance map")
        mi.create_dataset("objects", data=json.dumps(pin["objects"]))
        mi.create_dataset("optics", data=json.dumps(pin["optics"]))
        mi.create_dataset("height_gradient", data=np.asarray(wv["height_gradient"], np.float64))
        ps = pin["objects"].get("particles") or []
        pc = _group(mi, "particles", "NXcollection")
        pc.create_dataset("id", data=np.array([p["id"] for p in ps], np.int64))
        for k in ("material", "shape", "population"):
            pc.create_dataset(k, data=np.array([str(p.get(k, "")) for p in ps], dtype=h5py.string_dtype()))
        for k in ("x_nm", "y_nm", "equivalent_diameter_nm", "volume_nm3"):
            pc.create_dataset(k, data=np.array([float(p.get(k, np.nan)) for p in ps], np.float64))
        for k, shp in (("orientation_matrix", (3, 3)), ("euler_bunge_deg", (3,)), ("beam_direction_uvw", (3,))):
            pc.create_dataset(k, data=np.array([p.get(k, np.full(shp, np.nan)) for p in ps], np.float64).reshape((len(ps),) + shp))
        pc.create_dataset("size_nm", data=np.array([json.dumps(p.get("size_nm")) for p in ps], dtype=h5py.string_dtype()))
        pa = _group(e, "patch", "NXcollection")
        pa.create_dataset("frame_id", data=str(frame_id))
        for k in ("i0", "j0", "size"):
            pa.create_dataset(k, data=int(P[k]))
        pa.create_dataset("centre_x_nm", data=float(cx))
        pa.create_dataset("centre_y_nm", data=float(cy))
        pa.create_dataset("px_nm", data=float(px))
        pa.create_dataset("frame", data=json.dumps({k: desc[k] for k in ("sample", "frame", "optics")}))
        pa.create_dataset("timing", data=json.dumps(timing or {}))


def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


NOMAD_FILES = "https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A/files"


def download(url, path, timeout=120):
    """Fetch one training file by its direct download link into path (folders created); returns the path. Does
    nothing if the file is already there."""
    import pathlib
    import urllib.request
    path = pathlib.Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    with open(tmp, "rb") as f:
        head = f.read(8)
    if head != b"\x89HDF\r\n\x1a\n":                    # a NeXus file is HDF5; anything else is e.g. a web page
        tmp.unlink()
        raise IOError("%s did not return an HDF5/NeXus file (starts with %r): download it in the NOMAD file "
                      "browser instead, or use the file's raw download link" % (url, head))
    tmp.replace(path)
    return path


def tree(path, max_depth=6):
    """The file's HDF5 / NeXus layout as text: groups with their NX_class, datasets with shape and type."""
    import h5py
    lines = []

    def visit(name, o):
        depth = name.count("/")
        if depth >= max_depth:
            return
        ind = "  " * depth
        leaf = name.rsplit("/", 1)[-1]
        if isinstance(o, h5py.Dataset):
            lines.append("%s%s  %s %s" % (ind, leaf, "x".join(map(str, o.shape)) or "scalar", o.dtype))
        else:
            lines.append("%s%s/  (%s)" % (ind, leaf, _s(o.attrs.get("NX_class", ""))))
    with h5py.File(path, "r") as h:
        h.visititems(visit)
    return "\n".join(lines)


def read_patch(path):
    """One training patch as a dict: atomic (target), meso_image, wave {psi, incoherent, window_n, window_px_nm,
    height_gradient}, maps {cls, instance, thickness_nm}, objects, optics, patch, frame, spec, timing."""
    import h5py
    with h5py.File(path, "r") as h:
        e = h["entry1"]
        ev = e["measurement/event1"]
        mi = e["mesoscale_input"]
        pa = e["patch"]
        g = mi["exit_wave"]
        psi = (g["real"][()] + 1j * g["imag"][()]).astype(np.complex64)
        fr = json.loads(_s(pa["frame"][()]))
        out = dict(atomic=ev["image1/image_2d/real"][()], meso_image=ev["image2/image_2d/real"][()],
                   wave=dict(psi=psi, incoherent=mi["incoherent_intensity/real"][()] if "incoherent_intensity" in mi else None,
                             window_n=int(psi.shape[0]), window_px_nm=float(g.attrs["window_px_nm"]),
                             height_gradient=[float(v) for v in mi["height_gradient"][()]], rows="towards -y",
                             centre_nm=[float(pa["centre_x_nm"][()]), float(pa["centre_y_nm"][()])]),
                   maps=dict(cls=mi["class_map/real"][()], instance=mi["instance_map/real"][()],
                             thickness_nm=mi["projected_thickness/real"][()],
                             class_names=[_s(c) for c in mi["class_map"].attrs.get("class_names", [])]),
                   objects=json.loads(_s(mi["objects"][()])), optics=json.loads(_s(mi["optics"][()])),
                   patch=dict(i0=int(pa["i0"][()]), j0=int(pa["j0"][()]), size=int(pa["size"][()]),
                              x_nm=float(pa["centre_x_nm"][()]), y_nm=float(pa["centre_y_nm"][()]),
                              px_nm=float(pa["px_nm"][()]), frame_id=_s(pa["frame_id"][()])),
                   frame=fr["frame"], sample=fr["sample"], frame_optics=fr["optics"],
                   spec=json.loads(_s(e["sample/description"][()])), timing=json.loads(_s(pa["timing"][()])))
    return out
