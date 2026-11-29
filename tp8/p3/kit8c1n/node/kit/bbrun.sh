#!/bin/bash
# bbrun.sh OUT.json [betterbench run args...] (gpu02; TEST 20.11. COORD 12:22 B / D): BetterBench (~/gpu/ext/betterbench f72bb901, numpy from ~/gpu/ext/bb-deps)
# against the local server http://127.0.0.1:8090/v1, model deepseek-v4.1-flash, DEFAULT config (config/default.json) and default passes; writes OUT + OUT .html
OUT=${1:?OUT}; shift
cd $HOME/gpu/ext/betterbench || exit 1
export BETTERBENCH_NO_UPDATE_CHECK=1
exec python3 -I -c 'import sys; sys.path[:0] = ["/home/mikoskinen/gpu/ext/bb-deps", "/home/mikoskinen/gpu/ext/betterbench"]; from betterbench.cli import main; sys.argv = ["betterbench"] + sys.argv[1:]; sys.exit(main())' \
  run --endpoint http://127.0.0.1:8090/v1 --model deepseek-v4.1-flash --out "$OUT" "$@"
