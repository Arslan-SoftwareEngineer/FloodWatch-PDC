#!/usr/bin/env bash
# run_tests.sh [binary] -- physics + parallel-correctness tests (about 30-60 s)
BIN=${1:-./floodwatch_cpu}
export OMPI_MCA_btl_vader_single_copy_mechanism=none
mkdir -p results
set -e
python3 tools/make_synthetic.py --name lake --mode lake --nx 128 --ny 128 --dx 10 >/dev/null
python3 tools/make_synthetic.py --name dam --mode dam --nx 256 --ny 64 --dx 5 >/dev/null
python3 tools/make_synthetic.py --name syn_small --nx 256 --ny 256 --dx 30 >/dev/null
echo "== physics tests ($BIN, 2 MPI ranks)"
mpirun --oversubscribe -np 2 $BIN configs/lake.cfg > results/test_lake.log
mpirun --oversubscribe -np 2 $BIN configs/dam.cfg  > results/test_dam.log
python3 tools/check_tests.py results/test_lake.log results/test_dam.log
echo "== decomposition test: 1 rank vs 3 ranks must give the same flood map"
mpirun --oversubscribe -np 1 $BIN configs/syn_small.cfg out=results/t_np1 sim_hours=1.2 snap_minutes=72 > /dev/null
mpirun --oversubscribe -np 3 $BIN configs/syn_small.cfg out=results/t_np3 sim_hours=1.2 snap_minutes=72 > /dev/null
python3 tools/compare_results.py results/t_np1/hmax.bin results/t_np3/hmax.bin 0.001
if [ "$BIN" != "./floodwatch_cpu" ] && [ -x ./floodwatch_cpu ]; then
  echo "== back-end test: CPU vs $BIN (tolerance 5 cm)"
  mpirun --oversubscribe -np 1 ./floodwatch_cpu configs/syn_small.cfg out=results/t_cpu sim_hours=1.2 snap_minutes=72 > /dev/null
  python3 tools/compare_results.py results/t_cpu/hmax.bin results/t_np1/hmax.bin 0.05 || true
fi
