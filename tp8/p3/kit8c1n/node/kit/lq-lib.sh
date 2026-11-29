# s4hw-lib.sh (17.11.2026, tp8 S4 hardware bring-up, tp8/S4-HARDWARE.md) = s3hw-lib.sh with stopsrv / the engine-log check over BOTH
# pipeline containers ($CN leader, $CNF follower) and nicshow (the ConnectX hwmon). s3hw-lib.sh (tp8 S3 / S2 hardware run, tp8/S3-S2-MEASURED.md) = the gpu03 TP4 quick set's g3lib.sh (tp8/g3tp4q/scripts)
# with the AER path widened to BOTH riser cards (03:00 = PCIE2 via root port 00:03.1, 48:00 = PCIE4 via 40:03.1); sourced by s3hw-stage.sh.
# on gpu03. The helpers are the hero scripts' (hero2/scripts-qwen/qh-hero.sh, tp8/s1/g3tp4-ds.sh = hero2-ds.sh's) with the
# task's stop rules: memory >= 100 C or hotspot >= 105 C on any card, a new AER / firmware PCIe error on card 03:00's path
# (root port 00:03.1, the card's switch 01:00 / 02:00, 03:00.0 / .1), an amdgpu fault / reset line in the kernel log, or a GPU
# fault line in the engine log -> the server is stopped, the reason written to the run log and a STOP-* file.
# Needs O, LOG, CN, URL set by the caller.
CARDS=(); HW=(); PCI=()
# 26.11. 22:0x (MXFP4 TP8 agent, COORD 22:01): gpu03 has 8 cards since the owner's install; the kit sees ONLY the pair's four
# (c4:00 9d:00 48:00 03:00 = ROCR 0,5,6,7); the switch cards 87 / 8c / 92 / 95:00 are the owner's. KIT_BUSES overrides; other hosts: all cards.
KBUS=${KIT_BUSES:-$( [ "$(hostname -s)" = gpu03 ] && echo "c4:00 9d:00 48:00 03:00" )}
for d in /sys/class/drm/card*/device; do
  [ -e $d/pp_od_clk_voltage ] || continue
  r=$(readlink -f $d); [ -n "$KBUS" ] && [[ " $KBUS " != *" $(basename $r | cut -c6-10) "* ]] && continue
  CARDS+=($r); HW+=($(ls -d $d/hwmon/hwmon* | head -1)); PCI+=($(basename $r | cut -c6-10))
done
JHOT=105; MHOT=100; WARNC=95
COOLC=${COOLC:-45}; COOLTO=${COOLTO:-900}
A3PATH="0000:00:03.1 0000:01:00.0 0000:02:00.0 0000:03:00.0 0000:03:00.1 0000:40:03.1 0000:46:00.0 0000:47:00.0 0000:48:00.0 0000:48:00.1"
FS=$HOME/gpu/fan-state.txt
FLATS=$(for b in ${PCI[@]}; do awk -v k=$b '$1 == k {printf "%s=%s ", $1, $2}' $FS 2>/dev/null; done)
TOPF=$(awk 'NF >= 3 {print $3; exit}' $FS 2>/dev/null); TOPF=${TOPF:-50}

say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
capshow() { local i s=""; for i in ${!CARDS[@]}; do
  s="$s ${PCI[$i]}:cap=$(( $(cat ${HW[$i]}/power1_cap) / 1000000 ))W,vo=$(grep -A1 OD_VDDGFX_OFFSET: ${CARDS[$i]}/pp_od_clk_voltage | tail -1),j=$(( $(cat ${HW[$i]}/temp2_input) / 1000 ))C,m=$(( $(cat ${HW[$i]}/temp3_input) / 1000 ))C"
  done; echo "${s# }"; }
capok() { local i; for i in ${!CARDS[@]}; do [ "$(cat ${HW[$i]}/power1_cap)" = $(( $1 * 1000000 )) ] || return 1; done; }
vook() { local i; for i in ${!CARDS[@]}; do grep -A1 OD_VDDGFX_OFFSET: ${CARDS[$i]}/pp_od_clk_voltage | tail -1 | grep -q "^${VOFF:--50}mV$" || return 1; done; }
fanshow() { local i s=""; for i in ${!CARDS[@]}; do
  s="$s ${PCI[$i]}:fan=$(grep -E '^[0-4]: ' ${CARDS[$i]}/gpu_od/fan_ctrl/fan_curve | awk '{print $2"/"$3}' | tr '\n' ' ' | sed 's/ $//; s/ /,/g'),$(cat ${HW[$i]}/fan1_input)rpm,pwm$(cat ${HW[$i]}/pwm1 2>/dev/null)"
  done; echo "${s# }"; }
fanok() {   # fanok "03:00=P ..." TOP: points 0-3 = P %, point 4 = TOP % on every card (every card must be listed)
  local a b p i pts n=0
  for a in $1; do b=${a%%=*}; p=${a#*=}
    for i in ${!CARDS[@]}; do [ ${PCI[$i]} = $b ] || continue; n=$((n + 1))
      pts=$(grep -E '^[0-4]: ' ${CARDS[$i]}/gpu_od/fan_ctrl/fan_curve | awk '{print $3}' | tr -d '%' | tr '\n' ' ')
      [ "$pts" = "$p $p $p $p $2 " ] || return 1; done; done
  [ $n = ${#CARDS[@]} ]; }
# AER / firmware-first PCIe errors: sysfs counters (cor/nonfatal/fatal) on card 03:00's path, the root port totals, the
# firmware (APEI GHES) records of this boot, the kernel lines naming a device of that path, amdgpu fault / reset lines
aerpath() { local b p s=""
  for b in $A3PATH; do p=/sys/bus/pci/devices/$b
    s="$s $b:$(awk '$1=="TOTAL_ERR_COR"{print $2}' $p/aer_dev_correctable 2>/dev/null)/$(awk '$1=="TOTAL_ERR_NONFATAL"{print $2}' $p/aer_dev_nonfatal 2>/dev/null)/$(awk '$1=="TOTAL_ERR_FATAL"{print $2}' $p/aer_dev_fatal 2>/dev/null)"
  done
  for p in /sys/bus/pci/devices/0000:00:03.1 /sys/bus/pci/devices/0000:40:03.1; do
    s="$s rp$(basename $p | cut -c6-12):$(cat $p/aer_rootport_total_err_cor 2>/dev/null)/$(cat $p/aer_rootport_total_err_nonfatal 2>/dev/null)/$(cat $p/aer_rootport_total_err_fatal 2>/dev/null)"; done
  echo "${s# }"; }
aerkern() { local k; k=$(journalctl -k -b --no-pager 2>/dev/null)
  echo "apei $(grep -c 'Hardware error from APEI' <<< "$k") path-lines $(grep -cE 'device_id: 0000:(00:03\.1|01:00\.0|02:00\.0|03:00\.[01]|40:03\.1|46:00\.0|47:00\.0|48:00\.[01])' <<< "$k") amdgpu-fault $(grep -ciE 'amdgpu.*(page fault|gpu reset|ring .*timeout|VM_L2_PROTECTION|hang)' <<< "$k")"; }
aerall() { local i p s=""; for i in ${!CARDS[@]}; do p=${CARDS[$i]}
  s="$s ${PCI[$i]}:$(awk '$1=="TOTAL_ERR_COR"{print $2}' $p/aer_dev_correctable 2>/dev/null)/$(awk '$1=="TOTAL_ERR_NONFATAL"{print $2}' $p/aer_dev_nonfatal 2>/dev/null)/$(awk '$1=="TOTAL_ERR_FATAL"{print $2}' $p/aer_dev_fatal 2>/dev/null)"; done; echo "${s# }"; }
aershow() { echo "03:00 + 48:00 riser paths sysfs cor/nonfatal/fatal [$(aerpath)] | kernel [$(aerkern)] | every card's endpoint [$(aerall)]"; }
stopsrv() {   # stopsrv KIND WHY
  echo "$(date '+%F %T') VIRHE STOP $1: $2: the server is stopped" >> $LOG
  echo "$2" > $O/STOP-$1; docker stop -t 20 $CN ${CNF:-} > /dev/null 2>&1; }
sampler() {   # every 2 s: epoch,pci,power_w,edge_c,junction_c,memory_c,fan_rpm,pwm,sclk_mhz; the heat stop rule
  local i t p e j m f w c warned=""
  echo "epoch,pci,power_w,edge_c,junction_c,memory_c,fan_rpm,pwm,sclk_mhz" > $O/temps.csv
  while [ ! -e $O/TEMPS.stop ]; do
    t=$(date +%s.%N | cut -c1-14)
    for i in ${!CARDS[@]}; do
      p=$(cat ${HW[$i]}/power1_average 2>/dev/null || echo 0); e=$(cat ${HW[$i]}/temp1_input 2>/dev/null || echo 0)
      j=$(cat ${HW[$i]}/temp2_input 2>/dev/null || echo 0); m=$(cat ${HW[$i]}/temp3_input 2>/dev/null || echo 0)
      f=$(cat ${HW[$i]}/fan1_input 2>/dev/null || echo 0); w=$(cat ${HW[$i]}/pwm1 2>/dev/null || echo 0)
      c=$(grep '\*' ${CARDS[$i]}/pp_dpm_sclk 2>/dev/null | head -1 | awk '{print $2}' | tr -dc 0-9)
      j=$(( j / 1000 )); m=$(( m / 1000 ))
      echo "$t,${PCI[$i]},$(( p / 1000000 )),$(( e / 1000 )),$j,$m,$f,$w,${c:-0}" >> $O/temps.csv
      if [ $j -ge $JHOT ] || [ $m -ge $MHOT ]; then
        [ -e $O/STOP-HOT ] || stopsrv HOT "${PCI[$i]} hotspot $j C memory $m C (stop rule: memory >= $MHOT C or hotspot >= $JHOT C)"
      elif { [ $j -ge $WARNC ] || [ $m -ge $WARNC ]; } && [[ "$warned" != *"${PCI[$i]}"* ]]; then
        warned="$warned ${PCI[$i]}"; echo "$(date '+%F %T') NOTE: ${PCI[$i]} hotspot $j C memory $m C (>= $WARNC C, first time; stop rule 100 / 105 C)" >> $LOG
      fi
    done
    sleep 2
  done; }
watcher() {   # every 10 s: AER / firmware PCIe errors on 03:00's path, amdgpu kernel faults, engine GPU fault lines
  local p0 k0 p k n
  p0=$(aerpath); k0=$(aerkern)
  echo "$(date '+%F %T') watcher baseline: path [$p0] kernel [$k0]" >> $LOG
  while [ ! -e $O/TEMPS.stop ]; do
    sleep 10
    p=$(aerpath); k=$(aerkern)
    if [ "$p" != "$p0" ]; then
      [ -e $O/STOP-AER ] || stopsrv AER "riser path (03:00 / 48:00) AER counters changed: [$p0] -> [$p]"; p0=$p; fi
    if [ "$k" != "$k0" ]; then
      echo "$(date '+%F %T') kernel error counts changed: [$k0] -> [$k]: $(journalctl -k -b --no-pager -o short-iso 2>/dev/null | grep -E 'Hardware Error|amdgpu' | grep -E 'device_id: 0000|severity|fault|reset|timeout' | tail -6 | tr '\n' '|' | cut -c1-900)" >> $LOG
      [ "$(echo $k | awk '{print $4}')" != "$(echo $k0 | awk '{print $4}')" ] && { [ -e $O/STOP-AER ] || stopsrv AER "kernel lines naming a riser path (03:00 / 48:00): [$k0] -> [$k]"; }
      [ "$(echo $k | awk '{print $6}')" != "$(echo $k0 | awk '{print $6}')" ] && { [ -e $O/STOP-GPUFAULT ] || stopsrv GPUFAULT "amdgpu fault / reset lines in the kernel log: [$k0] -> [$k]"; }
      k0=$k
    fi
    # tp8 loop: NIC >= 95 C stop rule (the ConnectX-6 hwmon)
    for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = mlx5 ] || continue
      [ $(( $(cat $h/temp1_input 2>/dev/null || echo 0) / 1000 )) -ge 95 ] && { [ -e $O/STOP-NIC ] || stopsrv NIC "NIC asic $(( $(cat $h/temp1_input) / 1000 )) C (stop rule >= 95 C)"; }; break; done
    for c in $CN ${CNF:-}; do docker ps -q -f name=^/$c$ | grep -q . || continue
      [ -e $O/NOENGCHECK ] && continue   # s4hw: a deliberate kill / freeze test is running (its abort lines are the test)
      # tp8 loop 18.11.: --profile-ops prints a caveat naming 'page faults' with every table: not a fault line
      n=$(docker logs --since 15s $c 2>&1 | grep -v 'includes everything that call waited on' | grep -ciE 'device error|hipError|HSA_STATUS_ERROR|memory access fault|page fault|illegal|segfault')
      [ "$n" -gt 0 ] && { [ -e $O/STOP-GPUFAULT ] || stopsrv GPUFAULT "$n GPU fault line(s) in the $c engine log: $(docker logs --since 15s $c 2>&1 | grep -v 'includes everything that call waited on' | grep -iE 'device error|hipError|HSA_STATUS_ERROR|memory access fault|page fault|illegal|segfault' | head -3 | tr '\n' '|' | cut -c1-600)"; }
    done
  done; }
cool() {   # cool WHY: wait until every card's junction and memory are <= COOLC C (at most COOLTO s); one line
  local t0=$(date +%s) i j m s hot
  while :; do
    hot=0; s=""
    for i in ${!CARDS[@]}; do j=$(( $(cat ${HW[$i]}/temp2_input) / 1000 )); m=$(( $(cat ${HW[$i]}/temp3_input) / 1000 ))
      s="$s ${PCI[$i]}:$j/$m"; { [ $j -gt $COOLC ] || [ $m -gt $COOLC ]; } && hot=1; done
    [ $hot = 0 ] && { say "COOL $1: <= $COOLC C after $(( $(date +%s) - t0 )) s (junction/memory C)$s"; return 0; }
    [ $(( $(date +%s) - t0 )) -ge $COOLTO ] && { say "COOL $1: TIMEOUT after $COOLTO s, not all <= $COOLC C (junction/memory C)$s"; return 0; }
    sleep 10
  done; }
stopped() { ls $O/STOP-* > /dev/null 2>&1; }
alive() { ! stopped && [ -n "$(docker ps -q -f name=^/$CN$)" ] && curl -sf -m 10 $URL/health > /dev/null; }
mark() { python3 -c 'import json,sys,time; print(json.dumps(dict(section=sys.argv[1], name=sys.argv[2], ev=sys.argv[3], t=time.time())))' "$@" >> $O/marks.jsonl; }
pcr() { curl -s -m 60 -o /dev/null -w '%{http_code}' -X POST -d '' $URL/reset_prefix_cache 2>/dev/null; }
memline() {   # host memory: free -b, /dev/shm, the engine process's RSS parts (kB)
  local p; p=$(pgrep -x radiance | head -1); [ -z "$p" ] && p=$(pgrep -f 'radiance --model' | head -1)
  say "memory $1: free -b $(free -b | awk '/^Mem:/ {print "total "$2" used "$3" shared "$5" cache "$6" available "$7}') | /dev/shm $(du -sb /dev/shm 2>/dev/null | cut -f1) B | engine pid ${p:-none}: $(grep -E 'VmRSS|RssAnon|RssFile|RssShmem|VmLck|VmPin' /proc/${p:-0}/status 2>/dev/null | tr -s ' \t' ' ' | tr '\n' ' ')"; }
preflight() {   # preflight: the machine state the task requires before a start; returns 1 with a reason
  [ ${#CARDS[@]} = ${KIT_NCARDS:-4} ] || { echo "expected ${KIT_NCARDS:-4} cards, found ${#CARDS[@]}"; return 1; }   # P3 8C1N: KIT_NCARDS=8 with KIT_BUSES
  # s4hw: a container in docker's "dead" state (gpu02 holds one of 12.11., not this run's) is not counted
  # 18.11. 15:18 (TEST round 4): a container with NO devices (CPU-only, e.g. gpu03's x29-convert side job, COORD 13:07) is not counted; any with a device is
  for c in $(docker ps -aq --filter status=created --filter status=running --filter status=exited --filter status=paused --filter status=restarting --filter status=removing); do [ "$(docker inspect -f '{{len .HostConfig.Devices}}' $c)" = 0 ] || { echo "a container exists: not starting"; return 1; }; done
  capok ${CAPW:-210} || { echo "power caps are not ${CAPW:-210} W: $(capshow)"; return 1; }   # 20.11. TEST: CAPW / VOFF / NOFANCHK only for the coordinator's HERO300 run (COORD 09:45)
  vook || { echo "VDDGFX offset is not ${VOFF:--50}mV on every card: $(capshow)"; return 1; }
  [ "${NOFANCHK:-0}" = 1 ] || fanok "$FLATS" $TOPF || { echo "a fan curve differs from fan-state.txt [$FLATS] TOP $TOPF: $(fanshow)"; return 1; }
  pgrep -f "fanguard[.]sh" > /dev/null || { echo "fanguard is not running"; return 1; }
  return 0; }
startbg() { TS0=$(date '+%F %T'); rm -f $O/TEMPS.stop; sampler & SAMP=$!; watcher & WATCH=$!; }
stopbg() { touch $O/TEMPS.stop; sleep 3; kill $SAMP $WATCH 2> /dev/null; wait $SAMP $WATCH 2> /dev/null; }
finlines() {   # the end-of-run lines every run writes
  say "containers now: [$(docker ps -aq | tr '\n' ' ')]"
  say "power now: $(capshow) | 210 W x4: $(capok 210 && echo yes || echo NO) | -50 mV x4: $(vook && echo yes || echo NO)"
  say "fans now: $(fanshow) | = fan-state [$FLATS] TOP $TOPF: $(fanok "$FLATS" $TOPF && echo yes || echo NO)"
  say "fanguard lines since the start ($TS0): $(awk -v a="$TS0" 'substr($0,1,19) >= a' $HOME/gpu/fanguard.log | tr '\n' '|' | cut -c1-900)"
  say "AER after: $(aershow)"
  journalctl -k -b --no-pager -o short-iso --since "$TS0" 2>/dev/null > $O/kern.txt
  say "kernel log in the run's window: $(wc -l < $O/kern.txt) lines, $(grep -ciE 'amdgpu|kfd|Hardware Error|aer' $O/kern.txt) amdgpu / kfd / hardware-error / aer lines"; }
nicshow() {   # the ConnectX-6 hwmon: asic now / highest (crit 105 C)
  local h; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = mlx5 ] || continue
    echo "NIC asic $(( $(cat $h/temp1_input) / 1000 )) C (highest $(( $(cat $h/temp1_highest 2>/dev/null || echo 0) / 1000 )) C)"; return; done; echo "NIC hwmon not found"; }
nicctr() {   # the RoCE port counters a link run should leave at 0 (rx_discards_phy, out_of_sequence ...)
  local d=/sys/class/infiniband/rocep193s0/ports/1/hw_counters n s=""
  for n in out_of_sequence packet_seq_err local_ack_timeout_err rnr_nak_retry_err duplicate_request; do s="$s $n=$(cat $d/$n 2>/dev/null)"; done
  echo "${s# } rx_discards_phy=$(cat /sys/class/net/cx6/statistics/rx_dropped 2>/dev/null)/$(ethtool -S cx6 2>/dev/null | awk '$1=="rx_discards_phy:"{print $2}')"; }
