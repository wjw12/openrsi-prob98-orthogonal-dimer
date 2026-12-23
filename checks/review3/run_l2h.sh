for a in "0 1" "0 -1" "1 0" "2 0" "3 0"; do echo "== M, sign: $a"; nice python3 spectrum.py L2_H $a 2>&1 | grep -v "Warn\|^  [a-zA-Z]"; done
