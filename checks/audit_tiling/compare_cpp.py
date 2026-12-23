import sys, numeric
(numeric.sectors if "sectors" in sys.argv else numeric.cpp)(sys.argv[1])
