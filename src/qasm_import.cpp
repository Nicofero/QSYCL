#include "quantum/qasm.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>
#include <vector>

// OpenQASM -> Circuit importer. See quantum/qasm.hpp for what is supported.
//
// Pipeline: tokenize -> parse statements (expanding user gates and
// broadcasting registers as they are met) -> a flat list of primitive ops
// -> Circuit. The Circuit is built only at the end because QASM may
// declare registers anywhere before use, so the qubit count is unknown
// until the whole program has been read.

namespace quantum {
namespace {

constexpr double kPi = 3.14159265358979323846;

[[noreturn]] void fail(int line, const std::string& msg) {
    throw QasmError("from_qasm: line " + std::to_string(line) + ": " + msg);
}

// ---------------------------------------------------------------- lexer

enum class Tok { Ident, Number, String, Symbol, End };

struct Token {
    Tok kind;
    std::string text;
    int line;
};

bool is_ident_start(char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; }
bool is_ident_char(char c)  { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }
bool is_digit(char c)       { return std::isdigit(static_cast<unsigned char>(c)) != 0; }

std::vector<Token> tokenize(const std::string& src) {
    std::vector<Token> out;
    const std::size_t n = src.size();
    std::size_t i = 0;
    int line = 1;

    while (i < n) {
        const char c = src[i];
        if (c == '\n') { ++line; ++i; continue; }
        if (std::isspace(static_cast<unsigned char>(c))) { ++i; continue; }

        if (src.compare(i, 2, "//") == 0) {
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        if (src.compare(i, 2, "/*") == 0) {
            const std::size_t end = src.find("*/", i + 2);
            if (end == std::string::npos) fail(line, "unterminated /* comment");
            line += static_cast<int>(std::count(src.begin() + i, src.begin() + end, '\n'));
            i = end + 2;
            continue;
        }
        if (is_ident_start(c)) {
            std::size_t j = i;
            while (j < n && is_ident_char(src[j])) ++j;
            out.push_back({Tok::Ident, src.substr(i, j - i), line});
            i = j;
            continue;
        }
        if (src.compare(i, 2, "\xCF\x80") == 0) {          // UTF-8 'π' (OpenQASM 3)
            out.push_back({Tok::Ident, "pi", line});
            i += 2;
            continue;
        }
        if (is_digit(c) || (c == '.' && i + 1 < n && is_digit(src[i + 1]))) {
            std::size_t j = i;
            while (j < n && (is_digit(src[j]) || src[j] == '.')) ++j;
            if (j < n && (src[j] == 'e' || src[j] == 'E')) {
                std::size_t k = j + 1;
                if (k < n && (src[k] == '+' || src[k] == '-')) ++k;
                if (k < n && is_digit(src[k])) {
                    while (k < n && is_digit(src[k])) ++k;
                    j = k;
                }
            }
            out.push_back({Tok::Number, src.substr(i, j - i), line});
            i = j;
            continue;
        }
        if (c == '"') {
            const std::size_t end = src.find('"', i + 1);
            if (end == std::string::npos) fail(line, "unterminated string");
            out.push_back({Tok::String, src.substr(i + 1, end - i - 1), line});
            i = end + 1;
            continue;
        }
        if (src.compare(i, 2, "->") == 0 || src.compare(i, 2, "**") == 0) {
            out.push_back({Tok::Symbol, src.substr(i, 2), line});
            i += 2;
            continue;
        }
        if (std::string(";,()[]{}+-*/^=@").find(c) != std::string::npos) {
            out.push_back({Tok::Symbol, std::string(1, c), line});
            ++i;
            continue;
        }
        fail(line, std::string("unexpected character '") + c + "'");
    }
    out.push_back({Tok::End, "", line});
    return out;
}

// -------------------------------------------------------- program state

// The gate set every backend translates (see qasm.hpp).
// MCX becomes one Circuit::mcx() op; every backend handles GateType::MCX.
enum class Prim { H, X, Y, Z, S, SDG, T, TDG, RX, RY, RZ, CX, CZ, SWAP, CRX, CRY, CRZ, MCX };

bool is_two_qubit(Prim p) { return p >= Prim::CX && p != Prim::MCX; }

struct PrimOp {
    Prim kind;
    std::size_t a, b;   // MCX: a = target
    double angle;
    std::vector<std::size_t> controls;   // MCX only
};

struct Register {
    std::size_t offset;
    std::size_t size;
};

struct GateDef {
    std::vector<std::string> params;
    std::vector<std::string> qargs;
    std::vector<Token> body;   // terminated by an End token
    bool opaque = false;
};

struct Program {
    std::map<std::string, Register> qregs, cregs;
    std::size_t num_qubits = 0, num_clbits = 0;
    std::unordered_map<std::string, GateDef> gates;

    std::vector<PrimOp> ops;
    std::vector<bool> measured;                   // per qubit
    std::map<std::size_t, std::size_t> measures;  // classical bit -> qubit
    std::vector<std::size_t> untargeted_measures; // QASM3 `measure q;`

    int line = 0;   // line of the top-level statement being processed
    int depth = 0;  // user-gate expansion depth (guards self-recursion)

    void require_unmeasured(std::size_t q) const {
        if (measured[q]) {
            fail(line, "gate on qubit " + std::to_string(q) +
                 " after it was measured: mid-circuit measurement is not "
                 "supported (Circuit measures at the end)");
        }
    }

    void emit(Prim kind, std::size_t a, std::size_t b = 0, double angle = 0.0) {
        require_unmeasured(a);
        if (is_two_qubit(kind)) require_unmeasured(b);
        ops.push_back({kind, a, b, angle, {}});
    }

    void emit_mcx(const std::vector<std::size_t>& controls, std::size_t target) {
        for (std::size_t q : controls) require_unmeasured(q);
        require_unmeasured(target);
        ops.push_back({Prim::MCX, target, 0, 0.0, controls});
    }
};

// -------------------------------------------- built-in gate lowerings

// All lowerings are exact up to a global phase. Qubit arguments follow
// QASM order (controls first).
using Expand = void (*)(Program&, const double* p, const std::vector<std::size_t>& q);

constexpr std::size_t kVariadic = 0;   // nqubits for `mcx`: any number >= 2

struct Builtin {
    std::size_t nparams;
    std::size_t nqubits;
    Expand expand;
};

// Multi-controlled X with the last operand as target.
void mcx_last_target(Program& g, const std::vector<std::size_t>& q) {
    g.emit_mcx(std::vector<std::size_t>(q.begin(), q.end() - 1), q.back());
}

// U(theta, phi, lambda) = e^{i(phi+lambda)/2} RZ(phi) RY(theta) RZ(lambda)
void u3(Program& g, std::size_t q, double theta, double phi, double lambda) {
    g.emit(Prim::RZ, q, 0, lambda);
    g.emit(Prim::RY, q, 0, theta);
    g.emit(Prim::RZ, q, 0, phi);
}

// exp(-i theta/2 Z(x)Z)
void rzz(Program& g, std::size_t a, std::size_t b, double theta) {
    g.emit(Prim::CX, a, b);
    g.emit(Prim::RZ, b, 0, theta);
    g.emit(Prim::CX, a, b);
}

const std::unordered_map<std::string, Builtin>& builtins() {
    using P = const double*;
    using Q = const std::vector<std::size_t>&;
    static const std::unordered_map<std::string, Builtin> table = {
        {"id",   {0, 1, [](Program&, P, Q) {}}},
        {"x",    {0, 1, [](Program& g, P, Q q) { g.emit(Prim::X, q[0]); }}},
        {"y",    {0, 1, [](Program& g, P, Q q) { g.emit(Prim::Y, q[0]); }}},
        {"z",    {0, 1, [](Program& g, P, Q q) { g.emit(Prim::Z, q[0]); }}},
        {"h",    {0, 1, [](Program& g, P, Q q) { g.emit(Prim::H, q[0]); }}},
        {"s",    {0, 1, [](Program& g, P, Q q) { g.emit(Prim::S, q[0]); }}},
        {"sdg",  {0, 1, [](Program& g, P, Q q) { g.emit(Prim::SDG, q[0]); }}},
        {"t",    {0, 1, [](Program& g, P, Q q) { g.emit(Prim::T, q[0]); }}},
        {"tdg",  {0, 1, [](Program& g, P, Q q) { g.emit(Prim::TDG, q[0]); }}},
        {"sx",   {0, 1, [](Program& g, P, Q q) { g.emit(Prim::RX, q[0], 0, kPi / 2); }}},
        {"sxdg", {0, 1, [](Program& g, P, Q q) { g.emit(Prim::RX, q[0], 0, -kPi / 2); }}},
        {"rx",   {1, 1, [](Program& g, P p, Q q) { g.emit(Prim::RX, q[0], 0, p[0]); }}},
        {"ry",   {1, 1, [](Program& g, P p, Q q) { g.emit(Prim::RY, q[0], 0, p[0]); }}},
        {"rz",   {1, 1, [](Program& g, P p, Q q) { g.emit(Prim::RZ, q[0], 0, p[0]); }}},
        {"p",    {1, 1, [](Program& g, P p, Q q) { g.emit(Prim::RZ, q[0], 0, p[0]); }}},
        {"u1",   {1, 1, [](Program& g, P p, Q q) { g.emit(Prim::RZ, q[0], 0, p[0]); }}},
        {"u2",   {2, 1, [](Program& g, P p, Q q) { u3(g, q[0], kPi / 2, p[0], p[1]); }}},
        {"u3",   {3, 1, [](Program& g, P p, Q q) { u3(g, q[0], p[0], p[1], p[2]); }}},
        {"u",    {3, 1, [](Program& g, P p, Q q) { u3(g, q[0], p[0], p[1], p[2]); }}},
        {"U",    {3, 1, [](Program& g, P p, Q q) { u3(g, q[0], p[0], p[1], p[2]); }}},

        {"cx",   {0, 2, [](Program& g, P, Q q) { g.emit(Prim::CX, q[0], q[1]); }}},
        {"CX",   {0, 2, [](Program& g, P, Q q) { g.emit(Prim::CX, q[0], q[1]); }}},
        {"cnot", {0, 2, [](Program& g, P, Q q) { g.emit(Prim::CX, q[0], q[1]); }}},
        {"cz",   {0, 2, [](Program& g, P, Q q) { g.emit(Prim::CZ, q[0], q[1]); }}},
        {"swap", {0, 2, [](Program& g, P, Q q) { g.emit(Prim::SWAP, q[0], q[1]); }}},
        {"crx",  {1, 2, [](Program& g, P p, Q q) { g.emit(Prim::CRX, q[0], q[1], p[0]); }}},
        {"cry",  {1, 2, [](Program& g, P p, Q q) { g.emit(Prim::CRY, q[0], q[1], p[0]); }}},
        {"crz",  {1, 2, [](Program& g, P p, Q q) { g.emit(Prim::CRZ, q[0], q[1], p[0]); }}},
        {"cy",   {0, 2, [](Program& g, P, Q q) {
            g.emit(Prim::SDG, q[1]); g.emit(Prim::CX, q[0], q[1]); g.emit(Prim::S, q[1]);
        }}},
        // H = RY(pi/4) Z RY(-pi/4)
        {"ch",   {0, 2, [](Program& g, P, Q q) {
            g.emit(Prim::RY, q[1], 0, -kPi / 4);
            g.emit(Prim::CZ, q[0], q[1]);
            g.emit(Prim::RY, q[1], 0, kPi / 4);
        }}},
        // diag(1,1,1,e^{i l}) = (P(l/2) on control) * CRZ(l)
        {"cp",   {1, 2, [](Program& g, P p, Q q) {
            g.emit(Prim::CRZ, q[0], q[1], p[0]); g.emit(Prim::RZ, q[0], 0, p[0] / 2);
        }}},
        {"cu1",  {1, 2, [](Program& g, P p, Q q) {
            g.emit(Prim::CRZ, q[0], q[1], p[0]); g.emit(Prim::RZ, q[0], 0, p[0] / 2);
        }}},
        // qelib1.inc definition of cu3(theta, phi, lambda) c, t
        {"cu3",  {3, 2, [](Program& g, P p, Q q) {
            const double th = p[0], ph = p[1], la = p[2];
            g.emit(Prim::RZ, q[0], 0, (la + ph) / 2);
            g.emit(Prim::RZ, q[1], 0, (la - ph) / 2);
            g.emit(Prim::CX, q[0], q[1]);
            u3(g, q[1], -th / 2, 0, -(ph + la) / 2);
            g.emit(Prim::CX, q[0], q[1]);
            u3(g, q[1], th / 2, ph, 0);
        }}},
        {"rzz",  {1, 2, [](Program& g, P p, Q q) { rzz(g, q[0], q[1], p[0]); }}},
        {"rxx",  {1, 2, [](Program& g, P p, Q q) {
            g.emit(Prim::H, q[0]); g.emit(Prim::H, q[1]);
            rzz(g, q[0], q[1], p[0]);
            g.emit(Prim::H, q[0]); g.emit(Prim::H, q[1]);
        }}},
        {"ryy",  {1, 2, [](Program& g, P p, Q q) {
            g.emit(Prim::RX, q[0], 0, kPi / 2); g.emit(Prim::RX, q[1], 0, kPi / 2);
            rzz(g, q[0], q[1], p[0]);
            g.emit(Prim::RX, q[0], 0, -kPi / 2); g.emit(Prim::RX, q[1], 0, -kPi / 2);
        }}},

        {"ccx",  {0, 3, [](Program& g, P, Q q) { mcx_last_target(g, q); }}},
        {"c3x",  {0, 4, [](Program& g, P, Q q) { mcx_last_target(g, q); }}},
        {"c4x",  {0, 5, [](Program& g, P, Q q) { mcx_last_target(g, q); }}},
        {"mcx",  {0, kVariadic, [](Program& g, P, Q q) { mcx_last_target(g, q); }}},
        {"cswap", {0, 3, [](Program& g, P, Q q) {
            g.emit(Prim::CX, q[2], q[1]);
            g.emit_mcx({q[0], q[1]}, q[2]);
            g.emit(Prim::CX, q[2], q[1]);
        }}},
    };
    return table;
}

// --------------------------------------------------------------- parser

// Names visible inside a user gate body.
struct Scope {
    std::unordered_map<std::string, double> params;
    std::unordered_map<std::string, std::size_t> qubits;
};

// A quantum or classical operand: one bit, or a whole register (broadcast).
struct Operand {
    std::vector<std::size_t> bits;
    bool whole_register;
};

class Parser {
public:
    // `scope` is null at top level and points at the gate's arguments
    // while expanding a user-defined gate body.
    Parser(const std::vector<Token>& toks, Program& prog, const Scope* scope)
        : toks_(toks), prog_(prog), scope_(scope) {}

    void parse_all() {
        while (peek().kind != Tok::End) statement();
    }

private:
    const std::vector<Token>& toks_;
    std::size_t pos_ = 0;
    Program& prog_;
    const Scope* scope_;

    // --- token helpers ---
    const Token& peek(std::size_t k = 0) const {
        return toks_[std::min(pos_ + k, toks_.size() - 1)];
    }
    const Token& next() {
        const Token& t = peek();
        if (pos_ < toks_.size() - 1) ++pos_;
        return t;
    }
    bool is_sym(const Token& t, const char* s) const {
        return t.kind == Tok::Symbol && t.text == s;
    }
    bool accept(const char* sym) {
        if (!is_sym(peek(), sym)) return false;
        next();
        return true;
    }
    [[noreturn]] void error(const std::string& msg) const { fail(peek().line, msg); }
    std::string describe(const Token& t) const {
        return t.kind == Tok::End ? "end of input" : "'" + t.text + "'";
    }
    void expect(const char* sym) {
        if (!accept(sym)) error(std::string("expected '") + sym + "', got " + describe(peek()));
    }
    std::string ident(const char* what) {
        if (peek().kind != Tok::Ident) error(std::string("expected ") + what + ", got " + describe(peek()));
        return next().text;
    }
    std::size_t integer(const char* what) {
        const Token& t = peek();
        if (t.kind != Tok::Number ||
            !std::all_of(t.text.begin(), t.text.end(), [](char c) { return is_digit(c); })) {
            error(std::string("expected ") + what + " (a non-negative integer), got " + describe(t));
        }
        next();
        return std::stoull(t.text);
    }
    void skip_statement() {
        while (peek().kind != Tok::End && !is_sym(peek(), ";")) next();
        expect(";");
    }

    // --- statements ---
    void statement() {
        const Token& t = peek();
        if (!scope_) prog_.line = t.line;
        if (t.kind != Tok::Ident) error("expected a statement, got " + describe(t));
        const std::string& w = t.text;

        if (w == "barrier") { skip_statement(); return; }
        if (scope_) {   // inside a gate body only gate calls are allowed
            gate_call();
            return;
        }

        if (w == "OPENQASM") {
            next();
            if (peek().kind != Tok::Number) error("expected a version after OPENQASM");
            next();
            expect(";");
        } else if (w == "include") {
            next();
            if (peek().kind != Tok::String) error("expected a file name after include");
            const std::string file = next().text;
            if (file != "qelib1.inc" && file != "stdgates.inc") {
                error("include \"" + file + "\" is not supported (only qelib1.inc and "
                      "stdgates.inc, whose gates are built in)");
            }
            expect(";");
        } else if (w == "qreg" || w == "creg") {
            next();
            const std::string name = ident("a register name");
            expect("[");
            const std::size_t size = integer("a register size");
            expect("]");
            expect(";");
            declare(w == "qreg", name, size);
        } else if (w == "qubit" || w == "bit") {
            next();
            std::size_t size = 1;
            if (accept("[")) {
                size = integer("a register size");
                expect("]");
            }
            const std::string name = ident("a register name");
            expect(";");
            declare(w == "qubit", name, size);
        } else if (w == "gate" || w == "opaque") {
            gate_definition();
        } else if (w == "measure") {
            next();
            const Operand q = operand(true);
            if (accept("->")) {
                const Operand c = operand(false);
                expect(";");
                measure(q, &c);
            } else {
                expect(";");
                measure(q, nullptr);
            }
        } else if (is_sym(peek(1), "=") || is_sym(peek(1), "[")) {
            // OpenQASM 3:  c = measure q;   c[i] = measure q[j];
            const Operand c = operand(false);
            expect("=");
            if (peek().text != "measure") {
                error("only `<bit> = measure <qubit>;` assignments are supported");
            }
            next();
            const Operand q = operand(true);
            expect(";");
            measure(q, &c);
        } else if (w == "reset" || w == "if" || w == "for" || w == "while" ||
                   w == "def" || w == "input" || w == "output") {
            error("'" + w + "' is not supported by the Circuit importer");
        } else {
            gate_call();
        }
    }

    void declare(bool quantum, const std::string& name, std::size_t size) {
        if (size == 0) error("register '" + name + "' has size 0");
        if (prog_.qregs.count(name) || prog_.cregs.count(name)) {
            error("register '" + name + "' is already declared");
        }
        if (quantum) {
            prog_.qregs[name] = {prog_.num_qubits, size};
            prog_.num_qubits += size;
            prog_.measured.resize(prog_.num_qubits, false);
        } else {
            prog_.cregs[name] = {prog_.num_clbits, size};
            prog_.num_clbits += size;
        }
    }

    void gate_definition() {
        const bool opaque = next().text == "opaque";
        const std::string name = ident("a gate name");
        GateDef def;
        def.opaque = opaque;
        if (accept("(")) {
            if (!accept(")")) {
                do def.params.push_back(ident("a parameter name")); while (accept(","));
                expect(")");
            }
        }
        do def.qargs.push_back(ident("a qubit argument name")); while (accept(","));

        if (opaque) {
            expect(";");
        } else {
            const int open_line = peek().line;
            expect("{");
            int depth = 1;
            while (true) {
                const Token& t = next();
                if (t.kind == Tok::End) fail(open_line, "gate '" + name + "' body is not closed");
                if (is_sym(t, "{")) ++depth;
                if (is_sym(t, "}") && --depth == 0) break;
                def.body.push_back(t);
            }
            def.body.push_back({Tok::End, "", peek().line});
        }
        prog_.gates[name] = std::move(def);
    }

    // A qubit (quantum=true) or classical-bit operand.
    Operand operand(bool quantum) {
        const std::string name = ident(quantum ? "a qubit" : "a classical bit");

        if (scope_) {   // gate body: arguments are plain names
            auto it = scope_->qubits.find(name);
            if (it == scope_->qubits.end()) error("'" + name + "' is not an argument of this gate");
            if (is_sym(peek(), "[")) error("indexing is not allowed inside a gate body");
            return {{it->second}, false};
        }

        const auto& regs = quantum ? prog_.qregs : prog_.cregs;
        auto it = regs.find(name);
        if (it == regs.end()) {
            error(std::string("undeclared ") + (quantum ? "quantum" : "classical") +
                  " register '" + name + "'");
        }
        const Register& r = it->second;
        if (accept("[")) {
            const std::size_t idx = integer("an index");
            expect("]");
            if (idx >= r.size) {
                error("index " + std::to_string(idx) + " out of range for register '" +
                      name + "[" + std::to_string(r.size) + "]'");
            }
            return {{r.offset + idx}, false};
        }
        Operand all{{}, true};
        for (std::size_t i = 0; i < r.size; ++i) all.bits.push_back(r.offset + i);
        return all;
    }

    void measure(const Operand& q, const Operand* c) {
        if (!c) {
            for (std::size_t qb : q.bits) {
                prog_.untargeted_measures.push_back(qb);
                prog_.measured[qb] = true;
            }
            return;
        }
        if (q.bits.size() != c->bits.size()) {
            error("measure: " + std::to_string(q.bits.size()) + " qubit(s) into " +
                  std::to_string(c->bits.size()) + " classical bit(s)");
        }
        for (std::size_t i = 0; i < q.bits.size(); ++i) {
            prog_.measures[c->bits[i]] = q.bits[i];   // a later write to a bit wins
            prog_.measured[q.bits[i]] = true;
        }
    }

    void gate_call() {
        const std::string name = ident("a gate name");

        std::vector<double> params;
        if (accept("(")) {
            if (!accept(")")) {
                do params.push_back(expression()); while (accept(","));
                expect(")");
            }
        }

        std::vector<Operand> args;
        do args.push_back(operand(true)); while (accept(","));
        expect(";");

        // Broadcasting: whole registers are applied element-wise and must
        // have equal sizes; single qubits are repeated.
        std::size_t width = 1;
        bool have_width = false;
        for (const auto& a : args) {
            if (!a.whole_register) continue;
            if (have_width && a.bits.size() != width) {
                error("gate '" + name + "': registers of different sizes cannot be broadcast");
            }
            width = a.bits.size();
            have_width = true;
        }
        for (std::size_t i = 0; i < width; ++i) {
            std::vector<std::size_t> qubits;
            for (const auto& a : args) qubits.push_back(a.whole_register ? a.bits[i] : a.bits[0]);
            apply(name, params, qubits);
        }
    }

    void apply(const std::string& name, const std::vector<double>& params,
               const std::vector<std::size_t>& qubits) {
        for (std::size_t i = 0; i < qubits.size(); ++i) {
            for (std::size_t j = i + 1; j < qubits.size(); ++j) {
                if (qubits[i] == qubits[j]) {
                    error("gate '" + name + "' uses qubit " + std::to_string(qubits[i]) + " twice");
                }
            }
        }
        auto arity = [&](std::size_t np, std::size_t nq) {
            if (params.size() != np || qubits.size() != nq) {
                error("gate '" + name + "' takes " + std::to_string(np) + " parameter(s) and " +
                      std::to_string(nq) + " qubit(s), got " + std::to_string(params.size()) +
                      " and " + std::to_string(qubits.size()));
            }
        };

        // A gate defined in the program takes precedence over a built-in.
        auto user = prog_.gates.find(name);
        if (user != prog_.gates.end()) {
            const GateDef& def = user->second;
            if (def.opaque) error("opaque gate '" + name + "' has no definition to import");
            arity(def.params.size(), def.qargs.size());
            if (prog_.depth > 64) error("gate '" + name + "' expands recursively");
            Scope scope;
            for (std::size_t i = 0; i < params.size(); ++i) scope.params[def.params[i]] = params[i];
            for (std::size_t i = 0; i < qubits.size(); ++i) scope.qubits[def.qargs[i]] = qubits[i];
            ++prog_.depth;
            Parser(def.body, prog_, &scope).parse_all();
            --prog_.depth;
            return;
        }

        auto it = builtins().find(name);
        if (it == builtins().end()) error("unknown gate '" + name + "'");
        if (it->second.nqubits == kVariadic) {
            if (params.size() != it->second.nparams || qubits.size() < 2) {
                error("gate '" + name + "' takes no parameters and at least 2 qubits "
                      "(controls..., target)");
            }
        } else {
            arity(it->second.nparams, it->second.nqubits);
        }
        it->second.expand(prog_, params.data(), qubits);
    }

    // --- angle expressions ---
    //   expr  := term (('+'|'-') term)*
    //   term  := unary (('*'|'/') unary)*
    //   unary := ('-'|'+') unary | power
    //   power := primary (('^'|'**') unary)?
    double expression() {
        double v = term();
        while (true) {
            if (accept("+")) v += term();
            else if (accept("-")) v -= term();
            else return v;
        }
    }
    double term() {
        double v = unary();
        while (true) {
            if (accept("*")) v *= unary();
            else if (accept("/")) v /= unary();
            else return v;
        }
    }
    double unary() {
        if (accept("-")) return -unary();
        if (accept("+")) return unary();
        const double base = primary();
        if (accept("^") || accept("**")) return std::pow(base, unary());
        return base;
    }
    double primary() {
        const Token& t = peek();
        if (t.kind == Tok::Number) {
            next();
            return std::stod(t.text);
        }
        if (accept("(")) {
            const double v = expression();
            expect(")");
            return v;
        }
        if (t.kind != Tok::Ident) error("expected a number, got " + describe(t));
        const std::string name = next().text;

        if (scope_) {
            auto it = scope_->params.find(name);
            if (it != scope_->params.end()) return it->second;
        }
        if (name == "pi") return kPi;
        if (name == "tau") return 2 * kPi;
        if (name == "euler") return std::exp(1.0);

        static const std::unordered_map<std::string, double (*)(double)> functions = {
            {"sin", [](double x) { return std::sin(x); }},
            {"cos", [](double x) { return std::cos(x); }},
            {"tan", [](double x) { return std::tan(x); }},
            {"asin", [](double x) { return std::asin(x); }},
            {"acos", [](double x) { return std::acos(x); }},
            {"atan", [](double x) { return std::atan(x); }},
            {"arcsin", [](double x) { return std::asin(x); }},
            {"arccos", [](double x) { return std::acos(x); }},
            {"arctan", [](double x) { return std::atan(x); }},
            {"exp", [](double x) { return std::exp(x); }},
            {"ln", [](double x) { return std::log(x); }},
            {"log", [](double x) { return std::log(x); }},
            {"sqrt", [](double x) { return std::sqrt(x); }},
        };
        auto fn = functions.find(name);
        if (fn == functions.end()) error("unknown identifier '" + name + "' in expression");
        expect("(");
        const double arg = expression();
        expect(")");
        return fn->second(arg);
    }
};

Circuit build_circuit(const Program& prog) {
    if (prog.num_qubits == 0) fail(prog.line, "the program declares no qubits");

    Circuit c(prog.num_qubits);
    for (const PrimOp& op : prog.ops) {
        switch (op.kind) {
        case Prim::H:    c.h(op.a); break;
        case Prim::X:    c.x(op.a); break;
        case Prim::Y:    c.y(op.a); break;
        case Prim::Z:    c.z(op.a); break;
        case Prim::S:    c.s(op.a); break;
        case Prim::SDG:  c.sdg(op.a); break;
        case Prim::T:    c.t(op.a); break;
        case Prim::TDG:  c.tdg(op.a); break;
        case Prim::RX:   c.rx(op.a, op.angle); break;
        case Prim::RY:   c.ry(op.a, op.angle); break;
        case Prim::RZ:   c.rz(op.a, op.angle); break;
        case Prim::CX:   c.cnot(op.a, op.b); break;
        case Prim::CZ:   c.cz(op.a, op.b); break;
        case Prim::SWAP: c.swap(op.a, op.b); break;
        case Prim::CRX:  c.crx(op.a, op.b, op.angle); break;
        case Prim::CRY:  c.cry(op.a, op.b, op.angle); break;
        case Prim::CRZ:  c.crz(op.a, op.b, op.angle); break;
        case Prim::MCX:  c.mcx(op.controls, op.a); break;
        }
    }
    for (const auto& [clbit, qubit] : prog.measures) c.measure(qubit);
    for (std::size_t qubit : prog.untargeted_measures) c.measure(qubit);
    return c;
}

} // namespace

Circuit from_qasm(const std::string& source) {
    Program prog;
    const std::vector<Token> tokens = tokenize(source);
    Parser(tokens, prog, nullptr).parse_all();
    return build_circuit(prog);
}

Circuit from_qasm_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw QasmError("from_qasm_file: cannot open '" + path + "'");
    std::ostringstream buf;
    buf << in.rdbuf();
    return from_qasm(buf.str());
}

} // namespace quantum
