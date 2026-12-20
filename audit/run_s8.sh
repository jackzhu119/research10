set -eu
cd "${1:?supply restored S8 directory}"
mkdir -p tmp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/code:${PYTHONPATH:-} TMPDIR=$PWD/tmp
python -B code/s8_test.py
python -B code/s8_independent.py --self-test
python -B code/worker.py S8 code/s8_timing.py code/run_s8.sh code/metrics.py code/s8_source.py code/validate_mat.py code/worker.py code/mat_trial_range.py code/stieger_reference.py code/format_stieger.py checks/S8-Source-Audit.json checks/S8-Drive-Receipts.json checks/S8-Analysis-Header.json checks/S8-History.json logs/S8Source.json logs/S7.json output/S8Source/files.json output/StiegerEvents/StiegerEvents-Later.zip output/S7/Stieger-later-{LR,UD}-pairs.csv.gz
python -B code/worker.py S8V code/s8_independent.py --verify
