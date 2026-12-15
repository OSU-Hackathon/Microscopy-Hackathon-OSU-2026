"""One-line summary of the official test's per-specimen JSON:  ... python -m mlm3.zone_axis ... | $PY summ.py <seed>"""
import json, sys
for line in sys.stdin:
    if line.startswith('{"sample"'):
        r = json.loads(line)
        print('%-18s seed %s: found %-5s (centre %.2f) | focus %.2f (df err %+.0f nm) | camera %.1f | misor %.0f mrad %s | %.0fs | eucZ %+.1f -> %+.3f um | err %s' % (r['sample'], sys.argv[1], r['found'], r['centre_offset_fraction'] if r['centre_offset_fraction'] is not None else -1, r['focus'], r['defocus_error_nm'], r['camera'], r['misorientation_mrad'] or -1, r['zone_axis'], r['seconds'], r['eucentric_error_start_um'], r['eucentric_error_end_um'], r['error']))
