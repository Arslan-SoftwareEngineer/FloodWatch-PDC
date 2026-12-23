#!/usr/bin/env bash
# bench.sh <config.cfg> -- run the standard experiment set and collect results in bench.csv
# Needs: floodwatch_cpu and (optionally) floodwatch_gpu in the current directory.
CFG=${1:-configs/synthetic.cfg}
NCORES=$(nproc)
OUT=bench.csv
echo "label,backend,ranks,threads,wall_s,mcells_per_s,steps" > $OUT
export OMPI_MCA_btl_vader_single_copy_mechanism=none
run () {   # label ranks threads binary [extra args]
  local label=$1 ranks=$2 threads=$3 bin=$4; shift 4
  echo ">>> $label (ranks=$ranks threads=$threads)"
  local line
  line=$(OMP_NUM_THREADS=$threads mpirun --bind-to none --oversubscribe -np $ranks ./$bin $CFG out=results/bench_tmp snap_minutes=360 sim_hours=${SIM_HOURS:-1} "$@" | grep '^SUMMARY')
  echo "$line"
  wall=$(echo "$line" | sed -E 's/.*wall_s=([0-9.]+).*/\1/')
  mc=$(echo "$line" | sed -E 's/.*mcells_per_s=([0-9.]+).*/\1/')
  st=$(echo "$line" | sed -E 's/.*steps=([0-9]+).*/\1/')
  echo "$label,$bin,$ranks,$threads,$wall,$mc,$st" >> $OUT
}
run "serial(1x1)" 1 1 floodwatch_cpu
for t in 2 4 $NCORES; do [ $t -le $NCORES ] && run "OpenMP x$t" 1 $t floodwatch_cpu; done
for r in 2 4; do [ $r -le $NCORES ] && run "MPI $r ranks" $r 1 floodwatch_cpu; done
HALF=$(( NCORES / 2 )); [ $HALF -ge 2 ] && run "MPI 2 x OMP $HALF" 2 $HALF floodwatch_cpu
if [ -x floodwatch_gpu ]; then
  run "GPU (1 rank)" 1 1 floodwatch_gpu
  run "GPU (2 ranks)" 2 1 floodwatch_gpu
fi
echo; column -s, -t $OUT
