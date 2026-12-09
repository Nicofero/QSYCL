#include "quantum/circuit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <ostream>
#include <string>
#include <vector>

// Circuit::draw(): a backend-independent text diagram in the style of
// Qiskit's text drawer, built only from the circuit's gate list.
//
// Layout: every qubit owns three text rows (box top, wire, box bottom);
// the bottom row of qubit k and the top row of qubit k+1 are the SAME row,
// so neighbouring boxes merge ("└───┘" over "┌───┐" gives "├───┤"). When
// the circuit measures, a classical register row and a bit-index row
// follow. Text is built as UTF-32 so every character is one column wide,
// then encoded as UTF-8.

namespace quantum {
namespace {

constexpr double kPi = 3.14159265358979323846;

// ------------------------------------------------------------- unicode

std::u32string widen(const std::string& s) {   // UTF-8 -> UTF-32
    std::u32string out;
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const int len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        char32_t cp = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
        for (int k = 1; k < len && i + k < s.size(); ++k) cp = (cp << 6) | (s[i + k] & 0x3F);
        out += cp;
        i += len;
    }
    return out;
}

std::string narrow(const std::u32string& s) {  // UTF-32 -> UTF-8 (BMP only)
    std::string out;
    for (char32_t cp : s) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    return out;
}

// Box-drawing characters as the set of directions they connect.
enum : int { kUp = 1, kDown = 2, kLeft = 4, kRight = 8 };

const std::map<char32_t, int>& box_dirs() {
    static const std::map<char32_t, int> m = {
        {U'─', kLeft | kRight}, {U'│', kUp | kDown},
        {U'┌', kRight | kDown}, {U'┐', kLeft | kDown},
        {U'└', kUp | kRight},   {U'┘', kUp | kLeft},
        {U'├', kUp | kDown | kRight}, {U'┤', kUp | kDown | kLeft},
        {U'┬', kLeft | kRight | kDown}, {U'┴', kLeft | kRight | kUp},
        {U'┼', kUp | kDown | kLeft | kRight},
    };
    return m;
}

int dirs_of(char32_t ch) {
    auto it = box_dirs().find(ch);
    return it == box_dirs().end() ? -1 : it->second;
}

// Combines two characters drawn on the same shared row: the bottom of one
// qubit's cell (a) and the top of the next qubit's cell (b).
char32_t merge(char32_t a, char32_t b) {
    if (a == U' ') return b;
    if (b == U' ' || a == b) return a;
    const int da = dirs_of(a), db = dirs_of(b);
    if (da < 0 || db < 0) return a;
    // A plain vertical line meeting a box edge that already carries its
    // connector (┬ or ┴) must not poke through the box.
    if (a == U'│' && (db & (kUp | kDown))) return b;
    if (b == U'│' && (da & (kUp | kDown))) return a;
    for (const auto& [ch, d] : box_dirs()) if (d == (da | db)) return ch;
    return a;
}

// --------------------------------------------------------------- labels

// "π/2", "-3π/4", "2π" for small multiples of pi; otherwise 4 significant digits.
std::string format_number(double v) {
    if (v == 0.0) return "0";
    for (int den : {1, 2, 3, 4, 6, 8}) {
        const double k = v * den / kPi;
        const double num = std::round(k);
        if (num != 0 && std::abs(k - num) < 1e-9 && std::abs(num) < 100) {
            std::string s = num < 0 ? "-" : "";
            if (std::abs(num) != 1) s += std::to_string(static_cast<long>(std::abs(num)));
            s += "π";
            if (den != 1) s += "/" + std::to_string(den);
            return s;
        }
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.4g", v);
    return buf;
}

// Angle i of `op`: the symbolic expression if there is one, else the number.
std::string format_angle(const GateOp& op, std::size_t i) {
    if (i < op.symbolic.size() && op.symbolic[i].is_symbolic()) {
        const Param& p = op.symbolic[i];
        std::string s;
        if (p.scale == -1.0) s = "-";
        else if (p.scale != 1.0) s = format_number(p.scale) + "*";
        s += "θ[" + std::to_string(p.index) + "]";
        if (p.offset > 0) s += " + " + format_number(p.offset);
        if (p.offset < 0) s += " - " + format_number(-p.offset);
        return s;
    }
    return i < op.params.size() ? format_number(op.params[i]) : "?";
}

std::string with_angles(const std::string& name, const GateOp& op, std::size_t count) {
    std::string s = name + "(";
    for (std::size_t i = 0; i < count; ++i) s += (i ? "," : "") + format_angle(op, i);
    return s + ")";
}

// ------------------------------------------------------------- elements

// What one operation draws on one qubit wire.
enum class Kind { Box, Control, Swap, Cross, Measure, MeasureCross };

struct Element {
    Kind kind;
    std::u32string label;      // Box only
    bool up = false;           // vertical line leaves through the top
    bool down = false;         // ... through the bottom
};

std::map<std::size_t, Element> elements_for(const GateOp& op) {
    std::map<std::size_t, Element> m;
    const auto& q = op.qubits;
    auto box = [&](std::size_t qb, const std::string& label) { m[qb] = {Kind::Box, widen(label)}; };
    auto ctrl = [&](std::size_t qb) { m[qb] = {Kind::Control, {}}; };

    switch (op.type) {
    case GateType::H:  box(q[0], "H"); break;
    case GateType::X:  box(q[0], "X"); break;
    case GateType::Y:  box(q[0], "Y"); break;
    case GateType::Z:  box(q[0], "Z"); break;
    case GateType::S:  box(q[0], op.dagger ? "Sdg" : "S"); break;
    case GateType::T:  box(q[0], op.dagger ? "Tdg" : "T"); break;
    case GateType::U:  box(q[0], with_angles("U", op, 3)); break;
    case GateType::RX: box(q[0], with_angles("Rx", op, 1)); break;
    case GateType::RY: box(q[0], with_angles("Ry", op, 1)); break;
    case GateType::RZ: box(q[0], with_angles("Rz", op, 1)); break;
    case GateType::CNOT: ctrl(q[0]); box(q[1], "X"); break;
    case GateType::CZ:   ctrl(q[0]); ctrl(q[1]); break;
    case GateType::SWAP: m[q[0]] = {Kind::Swap, {}}; m[q[1]] = {Kind::Swap, {}}; break;
    case GateType::CRX:  ctrl(q[0]); box(q[1], with_angles("Rx", op, 1)); break;
    case GateType::CRY:  ctrl(q[0]); box(q[1], with_angles("Ry", op, 1)); break;
    case GateType::CRZ:  ctrl(q[0]); box(q[1], with_angles("Rz", op, 1)); break;
    case GateType::MCX:
        for (std::size_t i = 0; i + 1 < q.size(); ++i) ctrl(q[i]);
        box(q.back(), "X");
        break;
    case GateType::MEASURE:   // Circuit::measure() never records one; draw it plainly
        for (std::size_t qb : q) box(qb, "M");
        return m;
    }
    // Wires strictly inside the span are crossed; set the connectors.
    const std::size_t lo = m.begin()->first, hi = m.rbegin()->first;
    for (std::size_t qb = lo + 1; qb < hi; ++qb) {
        if (!m.count(qb)) m[qb] = {Kind::Cross, {}};
    }
    for (auto& [qb, e] : m) {
        e.up = qb > lo;
        e.down = qb < hi;
    }
    return m;
}

struct Column {
    std::map<std::size_t, Element> cells;   // qubit -> element
    long clbit = -1;                        // measurement columns: classical bit
};

std::size_t width_of(const Column& col) {
    std::size_t w = 3;   // narrowest cell: "─■─"
    for (const auto& [q, e] : col.cells) {
        if (e.kind == Kind::Box) w = std::max(w, e.label.size() + 4);   // "┤ " label " ├"
    }
    if (col.clbit >= 0) w = std::max(w, std::to_string(col.clbit).size());
    return w;
}

// Renders one column into `rows` (one string per text row, all `w` wide).
void render(const Column& col, std::size_t n, std::size_t w, std::vector<std::u32string>& rows) {
    const std::size_t c = (w - 1) / 2;   // where vertical lines run
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const bool wire = r % 2 == 1 && r < 2 * n;
        const bool classical = r == 2 * n + 1;
        rows[r] = std::u32string(w, wire ? U'─' : classical ? U'═' : U' ');
    }

    for (const auto& [q, e] : col.cells) {
        std::u32string top(w, U' '), mid(w, U'─'), bot(w, U' ');
        switch (e.kind) {
        case Kind::Box: {   // natural width, centred on the connector column c
            const std::size_t bw = e.label.size() + 4;
            const std::size_t o = c - (bw - 1) / 2;
            top.replace(o, bw, U'┌' + std::u32string(bw - 2, U'─') + U'┐');
            mid.replace(o, bw, U"┤ " + e.label + U" ├");
            bot.replace(o, bw, U'└' + std::u32string(bw - 2, U'─') + U'┘');
            if (e.up) top[c] = U'┴';
            if (e.down) bot[c] = U'┬';
            break;
        }
        case Kind::Control:
        case Kind::Swap:
        case Kind::Cross:
            mid[c] = e.kind == Kind::Control ? U'■' : e.kind == Kind::Swap ? U'X' : U'┼';
            if (e.up) top[c] = U'│';
            if (e.down) bot[c] = U'│';
            break;
        case Kind::Measure:
            top.replace(c - 1, 3, U"┌─┐");
            mid.replace(c - 1, 3, U"┤M├");
            bot.replace(c - 1, 3, U"└╥┘");
            break;
        case Kind::MeasureCross:
            top[c] = U'║';
            mid[c] = U'╫';
            bot[c] = U'║';
            break;
        }
        for (std::size_t i = 0; i < w; ++i) {
            rows[2 * q][i] = merge(rows[2 * q][i], top[i]);
            rows[2 * q + 2][i] = merge(bot[i], rows[2 * q + 2][i]);
        }
        rows[2 * q + 1] = mid;
    }

    if (col.clbit >= 0) {   // down to the classical register, with the bit index below
        rows[2 * n + 1][c] = U'╩';
        const std::u32string idx = widen(std::to_string(col.clbit));
        rows[2 * n + 2].replace(std::min(c, w - idx.size()), idx.size(), idx);
    }
}

} // namespace

std::string Circuit::draw(std::size_t max_width) const {
    const std::size_t n = num_qubits_;

    // Gate columns: each op goes into the first column after the last one
    // that uses any wire in its span, so lines never cross another gate.
    std::vector<Column> columns;
    std::vector<std::size_t> next_free(n, 0);
    for (const GateOp& op : ops_) {
        if (op.qubits.empty()) continue;
        auto cells = elements_for(op);
        const std::size_t lo = cells.begin()->first, hi = cells.rbegin()->first;
        std::size_t col = 0;
        for (std::size_t q = lo; q <= hi; ++q) col = std::max(col, next_free[q]);
        for (std::size_t q = lo; q <= hi; ++q) next_free[q] = col + 1;
        if (columns.size() <= col) columns.resize(col + 1);
        for (auto& [q, e] : cells) columns[col].cells[q] = std::move(e);
    }
    // Readout, as Qiskit draws it: one column per measurement, in classical-
    // bit order, with a double line down to the classical register.
    for (std::size_t k = 0; k < measured_.size(); ++k) {
        Column col;
        col.clbit = static_cast<long>(k);
        col.cells[measured_[k]] = {Kind::Measure, {}};
        for (std::size_t q = measured_[k] + 1; q < n; ++q) col.cells[q] = {Kind::MeasureCross, {}};
        columns.push_back(std::move(col));
    }

    // Row labels (right-aligned, like Qiskit).
    const bool classical = !measured_.empty();
    const std::size_t num_rows = 2 * n + 1 + (classical ? 2 : 0);
    std::vector<std::u32string> labels(num_rows);
    for (std::size_t q = 0; q < n; ++q) labels[2 * q + 1] = widen("q_" + std::to_string(q) + ": ");
    if (classical) labels[2 * n + 1] = widen("c: " + std::to_string(measured_.size()) + "/");
    std::size_t label_width = 0;
    for (const auto& l : labels) label_width = std::max(label_width, l.size());
    for (auto& l : labels) l.insert(0, label_width - l.size(), U' ');

    // Render every column, then fold into pages of at most max_width
    // characters: "»" ends a folded line, "«" starts its continuation.
    std::vector<std::vector<std::u32string>> rendered;
    std::vector<std::size_t> widths;
    for (const auto& col : columns) {
        widths.push_back(width_of(col));
        rendered.emplace_back(num_rows);
        render(col, n, widths.back(), rendered.back());
    }

    std::vector<std::pair<std::size_t, std::size_t>> pages;   // [first, last) columns
    std::size_t first = 0;
    do {
        std::size_t last = first;
        std::size_t used = label_width + (first > 0 ? 1 : 0);   // "«" on continuations
        while (last < columns.size()) {
            const std::size_t marker = last + 1 < columns.size() ? 1 : 0;   // room for "»"
            if (max_width && last > first && used + widths[last] + marker > max_width) break;
            used += widths[last];
            ++last;
        }
        pages.emplace_back(first, last);
        first = last;
    } while (first < columns.size());

    std::string out;
    for (std::size_t p = 0; p < pages.size(); ++p) {
        if (p) out += "\n";
        const bool continued = p > 0, folded = p + 1 < pages.size();
        for (std::size_t r = 0; r < num_rows; ++r) {
            std::u32string line = (continued ? U"«" : U"") + labels[r];
            for (std::size_t c = pages[p].first; c < pages[p].second; ++c) line += rendered[c][r];
            if (folded) line += U'»';
            const std::size_t end = line.find_last_not_of(U' ');
            out += narrow(line.substr(0, end == std::u32string::npos ? 0 : end + 1)) + "\n";
        }
    }
    return out;
}

std::ostream& operator<<(std::ostream& os, const Circuit& circuit) {
    return os << circuit.draw();
}

} // namespace quantum
