#! /bin/bash
#SBATCH -J qmio_diagnose
#SBATCH -N 1
#SBATCH -p qpu
#SBATCH -c 1
#SBATCH -t 00:20:00
#SBATCH --mem=2G
#SBATCH -o qmio_diagnose_%j.out

# Finds which circuits the QMIO server rejects. Each case isolates one
# hypothesis; every case runs at optimization levels 1 (default), 0 and 2.
# For each submission the log shows the exported program, the config and the
# QMIO reply (QMIO_DEBUG=1), then the counts or the error.
#
#   sbatch scripts/qmio_diagnose.sh        (100 shots per circuit, 21 circuits)
#
# Reading the result:
#   bell_2q works, idle_q2_3q fails      -> a 3-qubit register alone breaks it
#   x_q2_3q fails                        -> physical qubit 2 / its mapping is the problem
#   cx_12_3q fails, x_q2_3q works        -> the q1-q2 coupling is the problem
#   swap_2q fails                        -> the server does not handle "swap" (explains QFT)
#   a case fails at level 1 only         -> the mapping pass (DefaultMappingPass) is the problem

set -uo pipefail

BIN="${BIN:-./build/run_qasm}"
SHOTS="${SHOTS:-100}"
LEVELS="${LEVELS:-1 0 2}"

source "$STORE/intel/oneapi/setvars.sh" > /dev/null
module load qmio/hpc gcc/12.3.0 cunqa/2.4.0-python-3.11.9-mpi
mkdir -p "$STORE/.qpu"
echo "${ZMQ_SERVER:-}" > "$STORE/.qpu/zmq_server.txt"

if [[ ! -x "$BIN" ]]; then
    echo "error: $BIN not found -- build first (cmake --build build --target run_qasm)" >&2
    exit 1
fi

DIR=$(mktemp -d)
trap 'rm -rf "$DIR"; echo "" > "$STORE/.qpu/zmq_server.txt"' EXIT
HDR='OPENQASM 2.0;
include "qelib1.inc";'

# name | body (the importer lowers everything to QSYCL gates; the backend re-exports it)
cat > "$DIR/bell_2q.qasm"     <<EOF
$HDR
qreg q[2]; creg c[2];
h q[0]; cx q[0],q[1];
measure q -> c;
EOF
cat > "$DIR/idle_q2_3q.qasm"  <<EOF
$HDR
qreg q[3]; creg c[3];
h q[0]; cx q[0],q[1];
measure q -> c;
EOF
cat > "$DIR/x_q2_3q.qasm"     <<EOF
$HDR
qreg q[3]; creg c[3];
x q[2];
measure q -> c;
EOF
cat > "$DIR/cx_12_3q.qasm"    <<EOF
$HDR
qreg q[3]; creg c[3];
x q[1]; cx q[1],q[2];
measure q -> c;
EOF
cat > "$DIR/ghz_3q.qasm"      <<EOF
$HDR
qreg q[3]; creg c[3];
h q[0]; cx q[0],q[1]; cx q[1],q[2];
measure q -> c;
EOF
cat > "$DIR/swap_2q.qasm"     <<EOF
$HDR
qreg q[2]; creg c[2];
x q[0]; swap q[0],q[1];
measure q -> c;
EOF
cat > "$DIR/rz_cx_2q.qasm"    <<EOF
$HDR
qreg q[2]; creg c[2];
h q[0]; h q[1]; rz(0.3) q[1]; cx q[0],q[1]; rz(-0.3) q[1]; cx q[0],q[1];
measure q -> c;
EOF

declare -A RESULT
CASES="bell_2q idle_q2_3q x_q2_3q cx_12_3q ghz_3q swap_2q rz_cx_2q"
for level in $LEVELS; do
    for name in $CASES; do
        echo
        echo "=================== $name, optimization level $level ==================="
        out=$(QMIO_DEBUG=1 QMIO_OPTIMIZATION_LEVEL=$level "$BIN" "$DIR/$name.qasm" qmio "$SHOTS" 2>&1)
        echo "$out"
        if grep -q "^error:" <<< "$out"; then RESULT[$name,$level]="FAIL"; else RESULT[$name,$level]="ok"; fi
    done
done

echo
echo "=================== summary ==================="
printf "%-12s" "case"; for level in $LEVELS; do printf " level%-3s" "$level"; done; echo
for name in $CASES; do
    printf "%-12s" "$name"
    for level in $LEVELS; do printf " %-8s" "${RESULT[$name,$level]}"; done
    echo
done
