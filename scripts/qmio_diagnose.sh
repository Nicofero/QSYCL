#! /bin/bash
#SBATCH -J qmio_diagnose
#SBATCH -N 1
#SBATCH -p qpu
#SBATCH -c 1
#SBATCH -t 00:30:00
#SBATCH --mem=2G
#SBATCH -o qmio_diagnose_%j.out

# QMIO diagnostics, second round (after job 634045). Rebuild run_qasm first:
#   cmake --build build --target run_qasm && sbatch scripts/qmio_diagnose.sh
#
#  A. Correctness: small circuits with a known answer, run on QMIO and on the
#     noise-free CPU backend; QMIO's most frequent outcome must match the CPU's.
#     Checks the bit-order fix (c[0] is the leftmost character of QMIO's keys),
#     SWAP exported as three CNOTs, and U exported as u3.
#  B. Gate coverage: one circuit per gate the exporter writes.
#  C. Optimization levels 0/1/2 on circuits that failed in 634045 (now actually
#     applied: QMIO_OPTIMIZATION_LEVEL was not in that build).
#  D. Coupling map: "x a; cx a,b" for every ordered pair of PROBE_QUBITS, placed
#     with QMIO_QUBIT_MAP. Uncoupled pairs fail at compile time on the server, so
#     they cost no QPU time. P(11) measures how well each pair works.
#
# Knobs: BIN, SHOTS (A-C, default 200), PROBE_SHOTS (D, default 100),
#        PROBE_QUBITS (D, default "0 1 2 3 4 5 6 7").

set -uo pipefail

BIN="${BIN:-./build/run_qasm}"
SHOTS="${SHOTS:-200}"
PROBE_SHOTS="${PROBE_SHOTS:-100}"
PROBE_QUBITS="${PROBE_QUBITS:-0 1 2 3 4 5 6 7}"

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

# write NAME QUBITS BODY: a circuit measuring every qubit
write() {
    printf '%s\nqreg q[%s]; creg c[%s];\n%s\nmeasure q -> c;\n' "$HDR" "$2" "$2" "$3" > "$DIR/$1.qasm"
}

# most frequent outcome in run_qasm's output ("  0101 : 37" lines)
top() { awk '/^  [01]+ : [0-9]+$/ { if ($3 > best) { best = $3; out = $1 } } END { print (length(out) ? out : "-") }'; }
# fraction of shots on outcome $2
frac() { awk -v k="$2" '/^  [01]+ : [0-9]+$/ { t += $3; if ($1 == k) c = $3 } END { printf "%.2f", t ? c / t : 0 }' <<< "$1"; }

# run NAME [VAR=VALUE ...]: QMIO run with debug output; sets OUT and STATUS
run_qmio() {
    local name="$1"; shift
    OUT=$(env QMIO_DEBUG=1 "$@" "$BIN" "$DIR/$name.qasm" qmio "$SHOTS" 2>&1)
    if grep -q "^error:" <<< "$OUT"; then STATUS="FAIL"; else STATUS="ok"; fi
    echo "$OUT"
}

# ---------------------------------------------------------------- build check
write probe_build 1 "x q[0];"
out=$(QMIO_DEBUG=1 "$BIN" "$DIR/probe_build.qasm" qmio 10 2>&1)
if ! grep -q "optimization level" <<< "$out"; then
    echo "WARNING: $BIN is an old build (no 'optimization level' in its debug output)."
    echo "         Rebuild it (cmake --build build --target run_qasm) or sections C and D mean nothing."
fi

# --------------------------------------------------------------- A. correctness
#           name          qubits  body                                   (expected, noise-free)
write x_q0_3q     3 "x q[0];"                                            # q0=1        -> 001
write x_q2_3q     3 "x q[2];"                                            # q2=1        -> 100
write cx_01_3q    3 "x q[0]; cx q[0],q[1];"                              # q0=q1=1     -> 011
write swap_2q     2 "x q[0]; swap q[0],q[1];"                            # q1=1        -> 10
write u3_2q       2 "u3(pi,0,pi) q[1];"                                  # u3(pi,0,pi)=X on q1 -> 10
write bell_2q     2 "h q[0]; cx q[0],q[1];"                              # 00 or 11
A_CASES="x_q0_3q x_q2_3q cx_01_3q swap_2q u3_2q bell_2q"

declare -A A_STATUS A_QMIO A_CPU
for name in $A_CASES; do
    echo; echo "=================== A. $name ==================="
    run_qmio "$name"
    A_STATUS[$name]=$STATUS
    A_QMIO[$name]=$(top <<< "$OUT")
    A_CPU[$name]=$("$BIN" "$DIR/$name.qasm" cpu 2000 2>&1 | top)
done

# ------------------------------------------------------------ B. gate coverage
write g_y     1 "y q[0];"
write g_z     1 "h q[0]; z q[0]; h q[0];"
write g_s     1 "h q[0]; s q[0]; s q[0]; h q[0];"
write g_sdg   1 "h q[0]; sdg q[0]; sdg q[0]; h q[0];"
write g_t     1 "h q[0]; t q[0]; t q[0]; t q[0]; t q[0]; h q[0];"
write g_tdg   1 "h q[0]; tdg q[0]; tdg q[0]; tdg q[0]; tdg q[0]; h q[0];"
write g_rx    1 "rx(pi) q[0];"
write g_ry    1 "ry(pi) q[0];"
write g_rz    1 "h q[0]; rz(pi) q[0]; h q[0];"
write g_cz    2 "h q[1]; x q[0]; cz q[0],q[1]; h q[1];"
write g_crz   2 "x q[0]; h q[1]; crz(pi) q[0],q[1]; h q[1];"
write g_ccx   3 "x q[0]; x q[1]; ccx q[0],q[1],q[2];"
B_CASES="g_y g_z g_s g_sdg g_t g_tdg g_rx g_ry g_rz g_cz g_crz g_ccx"
declare -A B_STATUS B_QMIO B_CPU
for name in $B_CASES; do
    echo; echo "=================== B. $name ==================="
    run_qmio "$name"
    B_STATUS[$name]=$STATUS
    B_QMIO[$name]=$(top <<< "$OUT")
    B_CPU[$name]=$("$BIN" "$DIR/$name.qasm" cpu 2000 2>&1 | top)
done

# ---------------------------------------------------- C. optimization levels
write cx_12_3q 3 "x q[1]; cx q[1],q[2];"
write ghz_3q   3 "h q[0]; cx q[0],q[1]; cx q[1],q[2];"
C_CASES="cx_12_3q ghz_3q"
declare -A C_STATUS
for name in $C_CASES; do
    for level in 0 1 2; do
        echo; echo "=================== C. $name, optimization level $level ==================="
        run_qmio "$name" QMIO_OPTIMIZATION_LEVEL=$level
        C_STATUS[$name,$level]=$STATUS
    done
done

# ------------------------------------------------------------ D. coupling map
write pair 2 "x q[0]; cx q[0],q[1];"   # expected 11
declare -A D_RES
for a in $PROBE_QUBITS; do
    for b in $PROBE_QUBITS; do
        [[ "$a" == "$b" ]] && continue
        echo; echo "=================== D. cx $a -> $b ==================="
        out=$(QMIO_QUBIT_MAP="$a,$b" "$BIN" "$DIR/pair.qasm" qmio "$PROBE_SHOTS" 2>&1)
        echo "$out"
        if grep -q "^error:" <<< "$out"; then D_RES[$a,$b]="  -  "; else D_RES[$a,$b]=$(frac "$out" 11); fi
    done
done

# ---------------------------------------------------------------- summaries
echo; echo "=================== summary ==================="
echo
echo "A. correctness (QMIO's most frequent outcome vs the noise-free CPU's)"
printf "  %-10s %-6s %-8s %-8s %s\n" case run qmio cpu match
for name in $A_CASES; do
    m="no"; [[ "${A_QMIO[$name]}" == "${A_CPU[$name]}" ]] && m="yes"
    [[ "$name" == bell_2q && ( "${A_QMIO[$name]}" == 00 || "${A_QMIO[$name]}" == 11 ) ]] && m="yes (00/11)"
    printf "  %-10s %-6s %-8s %-8s %s\n" "$name" "${A_STATUS[$name]}" "${A_QMIO[$name]}" "${A_CPU[$name]}" "$m"
done
echo
echo "B. gate coverage"
printf "  %-10s %-6s %-8s %-8s %s\n" case run qmio cpu match
for name in $B_CASES; do
    m="no"; [[ "${B_QMIO[$name]}" == "${B_CPU[$name]}" ]] && m="yes"
    printf "  %-10s %-6s %-8s %-8s %s\n" "$name" "${B_STATUS[$name]}" "${B_QMIO[$name]}" "${B_CPU[$name]}" "$m"
done
echo
echo "C. optimization levels"
printf "  %-10s %-7s %-7s %-7s\n" case level0 level1 level2
for name in $C_CASES; do
    printf "  %-10s %-7s %-7s %-7s\n" "$name" "${C_STATUS[$name,0]}" "${C_STATUS[$name,1]}" "${C_STATUS[$name,2]}"
done
echo
echo "D. coupling map: P(11) for 'x a; cx a,b' (row a = control, column b = target; '-' = rejected by the server)"
printf "  %4s" "a\\b"; for b in $PROBE_QUBITS; do printf " %5s" "$b"; done; echo
for a in $PROBE_QUBITS; do
    printf "  %4s" "$a"
    for b in $PROBE_QUBITS; do
        if [[ "$a" == "$b" ]]; then printf " %5s" "."; else printf " %5s" "${D_RES[$a,$b]}"; fi
    done
    echo
done
