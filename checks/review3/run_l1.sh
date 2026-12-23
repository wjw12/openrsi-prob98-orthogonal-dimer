for a in "1 1" "1 -1" "-1 1" "-1 -1"; do echo "== inversion, spin reversal: $a"; nice python3 spectrum.py L1 $a 2>&1 | grep -v "Warn\|^  [a-zA-Z]"; done
