#! /bin/bash
#SBATCH -J qmio_diagnose
#SBATCH -N 1
#SBATCH -p qpu
#SBATCH -c 1
#SBATCH -t 00:30:00
#SBATCH --mem=2G
#SBATCH -o qmio_diagnose_%j.out

# QMIO diagnostics, third round. Rebuild run_qasm first:
#   cmake --build build --target run_qasm && sbatch scripts/qmio_diagnose.sh
#
# What the earlier rounds found (jobs 634045/634046, 634110):
#   - QMIO's result keys put c[0] first: fixed in the parser.
#   - CNOTs only run in their native direction. Among physical qubits 0-7 the
#     native pairs are 0->1, 2->1, 2->3, 4->3, 5->4, 6->3, 7->0. The exporter now
#     writes a reversed CNOT as H.H CX H.H (also inside SWAP, CZ, CRX/CRY/CRZ, MCX)
#     and rejects uncoupled pairs before sending anything.
#   - Physical qubits 0 and 1 return ~50/50 whatever the circuit (X on qubit 0
#     gave 1 only 48% of the time), so the gate tests of round two measured
#     qubit 0's noise, not the gates.
#
# This round:
#  A. Qubit quality: for each physical qubit in QUBITS, P(1) after X and P(0)
#     with no gate. Shows which qubits are usable.
#  B. Correctness on CHAIN (program qubit i -> physical CHAIN[i] through
#     QMIO_QUBIT_MAP): circuits with a known answer, QMIO's most frequent outcome
#     vs the noise-free CPU's, including SWAP, CZ, u3 and 3/4-qubit GHZ (which
#     need a reversed CNOT on the 3-2 link).
#  C. Gate coverage on CHAIN's first qubit (single-qubit gates) and first pair.
#  D. Optional (PROBE=1): coupling map over PROBE_QUBITS, as in round two.
#
# Knobs: BIN, SHOTS (default 200), QUBITS (A, default "0 1 2 3 4 5 6 7"),
#        CHAIN (B, C, default "5,4,3,2"), PROBE (default 0), PROBE_QUBITS.

set -uo pipefail

BIN="${BIN:-./build/run_qasm}"
SHOTS="${SHOTS:-200}"
QUBITS="${QUBITS:-0 1 2 3 4 5 6 7}"
CHAIN="${CHAIN:-5,4,3,2}"
PROBE="${PROBE:-0}"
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

# run_qmio NAME [VAR=VALUE ...]: QMIO run with debug output; sets OUT and STATUS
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
    echo "WARNING: $BIN is an old build (no 'optimization level' in its debug output). Rebuild it first."
fi

# ------------------------------------------------------------ A. qubit quality
write one_x 1 "x q[0];"
write one_idle 1 "id q[0];"
declare -A A_X A_IDLE
for qb in $QUBITS; do
    echo; echo "=================== A. physical qubit $qb ==================="
    run_qmio one_x QMIO_QUBIT_MAP=$qb
    A_X[$qb]=$( [[ $STATUS == ok ]] && frac "$OUT" 1 || echo " -  ")
    run_qmio one_idle QMIO_QUBIT_MAP=$qb
    A_IDLE[$qb]=$( [[ $STATUS == ok ]] && frac "$OUT" 0 || echo " -  ")
done

# ------------------------------------------------- B. correctness on CHAIN
write x_q0_3q   3 "x q[0];"                                   # -> 001
write x_q2_3q   3 "x q[2];"                                   # -> 100
write cx_01_3q  3 "x q[0]; cx q[0],q[1];"                     # -> 011
write cx_10_2q  2 "x q[1]; cx q[1],q[0];"                     # reversed CNOT -> 11
write swap_2q   2 "x q[0]; swap q[0],q[1];"                   # -> 10
write cz_2q     2 "x q[0]; h q[1]; cz q[0],q[1]; h q[1];"     # -> 11
write u3_2q     2 "u3(pi,0,pi) q[1];"                         # u3(pi,0,pi) = X -> 10
write bell_2q   2 "h q[0]; cx q[0],q[1];"                     # 00 or 11
write ghz_3q    3 "h q[0]; cx q[0],q[1]; cx q[1],q[2];"       # 000 or 111
write ghz_4q    4 "h q[0]; cx q[0],q[1]; cx q[1],q[2]; cx q[2],q[3];"   # 0000 or 1111 (3-2 link reversed)
B_CASES="x_q0_3q x_q2_3q cx_01_3q cx_10_2q swap_2q cz_2q u3_2q bell_2q ghz_3q ghz_4q"
declare -A B_STATUS B_QMIO B_CPU B_P
for name in $B_CASES; do
    echo; echo "=================== B. $name on physical qubits $CHAIN ==================="
    run_qmio "$name" QMIO_QUBIT_MAP=$CHAIN
    B_STATUS[$name]=$STATUS
    B_QMIO[$name]=$(top <<< "$OUT")
    cpu_out=$("$BIN" "$DIR/$name.qasm" cpu 4000 2>&1)
    B_CPU[$name]=$(top <<< "$cpu_out")
    # probability QMIO puts on the noise-free outcomes (those the CPU produced)
    B_P[$name]=$(awk 'NR==FNR { if (/^  [01]+ : [0-9]+$/) good[$1] = 1; next }
                      /^  [01]+ : [0-9]+$/ { t += $3; if ($1 in good) c += $3 }
                      END { printf "%.2f", t ? c / t : 0 }' <(echo "$cpu_out") <(echo "$OUT"))
done

# ------------------------------------------------ C. gate coverage on CHAIN
write g_y    1 "y q[0];"
write g_z    1 "h q[0]; z q[0]; h q[0];"
write g_s    1 "h q[0]; s q[0]; s q[0]; h q[0];"
write g_sdg  1 "h q[0]; sdg q[0]; sdg q[0]; h q[0];"
write g_t    1 "h q[0]; t q[0]; t q[0]; t q[0]; t q[0]; h q[0];"
write g_tdg  1 "h q[0]; tdg q[0]; tdg q[0]; tdg q[0]; tdg q[0]; h q[0];"
write g_rx   1 "rx(pi) q[0];"
write g_ry   1 "ry(pi) q[0];"
write g_rz   1 "h q[0]; rz(pi) q[0]; h q[0];"
write g_crz  2 "x q[0]; h q[1]; crz(pi) q[0],q[1]; h q[1];"
C_CASES="g_y g_z g_s g_sdg g_t g_tdg g_rx g_ry g_rz g_crz"
declare -A C_STATUS C_QMIO C_CPU C_P
for name in $C_CASES; do
    echo; echo "=================== C. $name on physical qubits $CHAIN ==================="
    run_qmio "$name" QMIO_QUBIT_MAP=$CHAIN
    C_STATUS[$name]=$STATUS
    C_QMIO[$name]=$(top <<< "$OUT")
    C_CPU[$name]=$("$BIN" "$DIR/$name.qasm" cpu 2000 2>&1 | top)
    C_P[$name]=$(frac "$OUT" "${C_CPU[$name]}")
done

# ---------------------------------------------- D. coupling map (optional)
declare -A D_RES
if [[ "$PROBE" == "1" ]]; then
    write pair 2 "x q[0]; cx q[0],q[1];"   # expected 11
    for a in $PROBE_QUBITS; do
        for b in $PROBE_QUBITS; do
            [[ "$a" == "$b" ]] && continue
            echo; echo "=================== D. cx $a -> $b ==================="
            # QMIO_COUPLINGS="" sends the CNOT as written, so the server decides
            out=$(QMIO_COUPLINGS="" QMIO_QUBIT_MAP="$a,$b" "$BIN" "$DIR/pair.qasm" qmio "$SHOTS" 2>&1)
            echo "$out"
            if grep -q "^error:" <<< "$out"; then D_RES[$a,$b]="  -  "; else D_RES[$a,$b]=$(frac "$out" 11); fi
        done
    done
fi

# ---------------------------------------------------------------- summaries
echo; echo "=================== summary ==================="
echo
echo "A. qubit quality: P(1) after X, P(0) with no gate (1.00 = perfect, ~0.50 = unusable)"
printf "  %-6s %-7s %-7s\n" qubit "P(1|X)" "P(0|-)"
for qb in $QUBITS; do printf "  %-6s %-7s %-7s\n" "$qb" "${A_X[$qb]}" "${A_IDLE[$qb]}"; done
echo
echo "B. correctness on physical qubits $CHAIN"
echo "   (qmio/cpu = most frequent outcome; P(ok) = fraction of QMIO shots on noise-free outcomes)"
printf "  %-10s %-6s %-8s %-8s %-6s %s\n" case run qmio cpu "P(ok)" match
for name in $B_CASES; do
    m="no"; [[ "${B_QMIO[$name]}" == "${B_CPU[$name]}" ]] && m="yes"
    if [[ "$name" == bell_2q || "$name" == ghz_* ]]; then
        [[ "${B_QMIO[$name]}" =~ ^(0+|1+)$ ]] && m="yes (all 0 / all 1)"
    fi
    printf "  %-10s %-6s %-8s %-8s %-6s %s\n" "$name" "${B_STATUS[$name]}" "${B_QMIO[$name]}" "${B_CPU[$name]}" "${B_P[$name]}" "$m"
done
echo
echo "C. gate coverage on physical qubits $CHAIN (P(ok) = fraction of QMIO shots on the expected outcome)"
printf "  %-10s %-6s %-8s %-8s %-6s %s\n" case run qmio cpu "P(ok)" match
for name in $C_CASES; do
    m="no"; [[ "${C_QMIO[$name]}" == "${C_CPU[$name]}" ]] && m="yes"
    printf "  %-10s %-6s %-8s %-8s %-6s %s\n" "$name" "${C_STATUS[$name]}" "${C_QMIO[$name]}" "${C_CPU[$name]}" "${C_P[$name]}" "$m"
done
if [[ "$PROBE" == "1" ]]; then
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
fi
