alt() { rm -rf attack/$2; mkdir -p attack/$2; cp $1/check.py $1/parameters.npz attack/$2/; python3 - $1 attack/$2 "$3" "$4" <<'P'
import json, sys
d = json.load(open(sys.argv[1] + '/certificate.json'))
for k, v in (x.split('=') for x in sys.argv[3:] if x): d[k] = v
json.dump(d, open(sys.argv[2] + '/certificate.json', 'w')); print(sys.argv[2], d['g'], d.get('h'))
P
nice python3 -W ignore attack/$2/check.py L1 2>&1 | tail -3 | cut -c1-260; }
alt single_layer c2d_up g=65028675/100000000
alt g3d c3g_up g=6236/10000
alt h3d c3h_up h=731/10000
