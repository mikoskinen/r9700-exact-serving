#!/bin/bash
# seen.sh: mark every READY line now in COORD.md as handled (waitev.sh fires only on lines after this count).
grep -vE '^[0-9:]+ MXFP4 TP8 --' /home/mikoskinen/gpu/ds41/tp8/loop/COORD.md | grep -cE '(PREFILL|KERNEL) TEAM READY|PREFILL15 READY|^[0-9:]+ RSA READY|-> MXFP4 TP8.*READY' > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/ready-seen.txt; cat /home/mikoskinen/gpu/ds41/tp8/mx4tp8/ready-seen.txt
