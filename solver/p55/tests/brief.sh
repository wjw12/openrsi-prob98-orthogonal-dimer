#!/bin/sh
# short form of a climb log
sed -E 's/\(best [0-9.]+\) //; s/ without the gradient term//; s/\| k .* step/| step/; s/cpu.*//' "$1"
