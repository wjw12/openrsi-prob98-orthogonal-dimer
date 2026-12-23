#!/bin/bash
# Certificate at exact couplings from a solution of climb58. Usage (from prob98/): p58/certificate.sh x.bin g h folder L1=... L2_V=... L2_H=... L3_3D=... L3_2D=...   (g and h as fractions)
set -e
x=$1; g=$2; h=$3; out=$4; shift 4
mkdir -p $out/export $out/folder
./p55/export_new $x $out/export; ./p54/to49 $out/export/old.bin $out/export
t=$(python3 -c "import numpy as np; print(np.fromfile('$out/export/theta.bin', count=3)[2])")
PYTHONDONTWRITEBYTECODE=1 python3 -W ignore certify/final/make_certificate.py 3D $out/export rdm23_basis.bin $t $out/folder "$@"
python3 - $out/folder/certificate.json $g $h <<'P'
import json, sys
from fractions import Fraction as Fr
f = sys.argv[1]; d = json.load(open(f)); d['g'], d['h'] = str(Fr(sys.argv[2])), str(Fr(sys.argv[3])); json.dump(d, open(f, 'w'), indent=1); print(d)
P
cp certify/final/check.py $out/folder/
