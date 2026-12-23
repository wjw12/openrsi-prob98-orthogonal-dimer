"""Writes the tables that define the claim (cluster terms, placements, weights, reflections) from the certificate's check.py to clusters.json."""
import sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, 'run')
import check as K
out = {}
for c in K.CLUSTERS['3D']:
    out[c] = dict(weight=float(K.WEIGHT[c]), orientations=K.ORIENTATIONS[c], terms=[[float(w), s, o, F] for w, s, o, F in K.cluster_terms(c, '3D')],
                  place={f'{a}{s}': K.placement(c, (a, 0, 0), s) for a in (0, 1) for s in range(K.ORIENTATIONS[c])}, reflections=K.reflections(c, '3D'))
json.dump(out, open('clusters.json', 'w'))
