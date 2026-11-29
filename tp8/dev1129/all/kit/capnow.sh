#!/bin/bash
# capnow.sh NODE [BB:DD ...] (dev1129 ALL 29.11.; READ-ONLY): the power cap (W) and VDDGFX offset (mV) the cards run at NOW, read from sysfs
# over ssh -- nothing is written. With buses: those cards only (the pair's four on a node), else every amdgpu card of the node.
# Prints 'CAPW=<W> VOFF=<mV> <n> cards: <bus>:<W>W/<mV>mV ...'; exit 1 (and 'MIXED') when the cards differ, so a start never runs
# on a node whose cards are at different caps. The kits pass CAPW / VOFF to the node harness (mx4-lq-run.sh / gs-single.sh check
# 'caps == CAPW' instead of their 210 W default); they never set a cap.
set -uo pipefail
H=${1:?NODE}; shift; B="$*"
out=$(ssh -n -o ConnectTimeout=10 $H "B='$B'; [ -n \"\$B\" ] || B=\$(for d in /sys/class/drm/card*/device; do [ -e \$d/pp_od_clk_voltage ] && basename \$(readlink -f \$d) | cut -c6-10; done | sort -u)
  for b in \$B; do d=/sys/bus/pci/devices/0000:\$b.0; c=\$(cat \$d/hwmon/hwmon*/power1_cap 2>/dev/null); v=\$(grep -A1 OD_VDDGFX_OFFSET: \$d/pp_od_clk_voltage 2>/dev/null | tail -1 | tr -dc '0-9-'); echo \"\$b \$(( \${c:-0} / 1000000 )) \${v:-?}\"; done")
[ -n "$out" ] || { echo "capnow $H: no cards read"; exit 1; }
n=$(echo "$out" | wc -l); caps=$(echo "$out" | awk '{print $2}' | sort -u); vos=$(echo "$out" | awk '{print $3}' | sort -u)
list=$(echo "$out" | awk '{printf "%s:%sW/%smV ", $1, $2, $3}')
if [ $(echo "$caps" | wc -l) = 1 ] && [ $(echo "$vos" | wc -l) = 1 ]; then echo "CAPW=$caps VOFF=$vos $n cards: $list"; else echo "MIXED $n cards: $list"; exit 1; fi
