// Tests for Circuit::draw() (Qiskit-style text diagrams). Host-only: ./test_draw
#include "quantum/circuit.hpp"

#include <cstdio>
#include <sstream>
#include <string>

using namespace quantum;

static int failures = 0;

static void fail(const char* what, const std::string& drawing) {
    std::printf("FAIL %s\n%s", what, drawing.c_str());
    ++failures;
}

static void expect_drawing(const char* name, const std::string& got, const std::string& expected) {
    if (got != expected) {
        std::printf("FAIL %s\n--- expected\n%s--- got\n%s", name, expected.c_str(), got.c_str());
        ++failures;
    }
}

// Display width of a UTF-8 line: one column per code point.
static std::size_t columns(const std::string& line) {
    std::size_t n = 0;
    for (unsigned char ch : line) n += (ch & 0xC0) != 0x80;
    return n;
}

int main() {
    const double pi = 3.14159265358979323846;

    {   // Identical to Qiskit's text drawing of the same circuit.
        Circuit c(2);
        c.h(0).cnot(0, 1).measure(0).measure(1);
        expect_drawing("bell", c.draw(),
            "     ┌───┐     ┌─┐\n"
            "q_0: ┤ H ├──■──┤M├───\n"
            "     └───┘┌─┴─┐└╥┘┌─┐\n"
            "q_1: ─────┤ X ├─╫─┤M├\n"
            "          └───┘ ║ └╥┘\n"
            "c: 2/═══════════╩══╩═\n"
            "                0  1\n");
    }
    {   // Stacked boxes merge; CZ crosses q_1; swap.
        Circuit c(3);
        c.h(0).h(1).h(2).cz(0, 2).swap(0, 1);
        expect_drawing("parallel", c.draw(),
            "     ┌───┐\n"
            "q_0: ┤ H ├─■──X─\n"
            "     ├───┤ │  │\n"
            "q_1: ┤ H ├─┼──X─\n"
            "     ├───┤ │\n"
            "q_2: ┤ H ├─■────\n"
            "     └───┘\n");
    }
    {   // Narrow box over a wide one in the same column; symbolic and pi angles.
        Circuit c(3);
        auto t = c.new_params(2);
        c.cnot(0, 1).ry(2, t[0]).crz(2, 0, -2.0 * t[1] + pi / 4);
        expect_drawing("mixed widths", c.draw(),
            "                 ┌───────────────────┐\n"
            "q_0: ─────■──────┤ Rz(-2*θ[1] + π/4) ├\n"
            "        ┌─┴─┐    └─────────┬─────────┘\n"
            "q_1: ───┤ X ├──────────────┼──────────\n"
            "     ┌──┴───┴───┐          │\n"
            "q_2: ┤ Ry(θ[0]) ├──────────■──────────\n"
            "     └──────────┘\n");
    }
    {   // MCX and daggers: controls ■, target box X.
        Circuit c(4);
        c.mcx({0, 3, 1}, 2).sdg(0).tdg(3);
        expect_drawing("mcx", c.draw(),
            "          ┌─────┐\n"
            "q_0: ──■──┤ Sdg ├\n"
            "       │  └─────┘\n"
            "q_1: ──■─────────\n"
            "     ┌─┴─┐\n"
            "q_2: ┤ X ├───────\n"
            "     └─┬─┘┌─────┐\n"
            "q_3: ──■──┤ Tdg ├\n"
            "          └─────┘\n");
    }
    {   // Readout order: bit 0 is qubit 1, bit 1 is qubit 0.
        Circuit c(2);
        c.x(1).measure(1).measure(0);
        expect_drawing("readout order", c.draw(),
            "             ┌─┐\n"
            "q_0: ────────┤M├\n"
            "     ┌───┐┌─┐└╥┘\n"
            "q_1: ┤ X ├┤M├─╫─\n"
            "     └───┘└╥┘ ║\n"
            "c: 2/══════╩══╩═\n"
            "           0  1\n");
    }
    {   // One qubit; an empty circuit is just its labels.
        Circuit one(1);
        one.h(0).t(0);
        expect_drawing("one qubit", one.draw(),
            "     ┌───┐┌───┐\n"
            "q_0: ┤ H ├┤ T ├\n"
            "     └───┘└───┘\n");
        expect_drawing("empty", Circuit(2).draw(), "\nq_0:\n\nq_1:\n\n");
    }
    {   // Labels are right-aligned past 10 qubits.
        Circuit c(11);
        c.cnot(10, 9);
        const std::string d = c.draw();
        if (d.find("\n q_0: ") == std::string::npos || d.find("\nq_10: ") == std::string::npos)
            fail("wide labels", d);
    }
    {   // Folding: no line exceeds max_width; pages are marked » / «; 0 never folds.
        Circuit c(3);
        for (int i = 0; i < 30; ++i) c.rx(i % 3, 0.1 * i).cnot(i % 3, (i + 1) % 3);
        c.measure(0).measure(1).measure(2);
        for (std::size_t width : {40u, 60u, 80u}) {
            const std::string d = c.draw(width);
            std::istringstream lines(d);
            std::string line;
            bool too_long = false;
            while (std::getline(lines, line)) too_long |= columns(line) > width;
            if (too_long) fail("line longer than max_width", d);
            if (d.find("»") == std::string::npos || d.find("«q_0: ") == std::string::npos)
                fail("fold markers", d);
        }
        const std::string flat = c.draw(0);
        if (flat.find("»") != std::string::npos) fail("draw(0) folded", flat);
        if (c.draw() != c.draw(80)) fail("default width is 80", c.draw());
    }
    {   // operator<< prints draw().
        Circuit c(1);
        c.x(0);
        std::ostringstream os;
        os << c;
        if (os.str() != c.draw()) fail("operator<<", os.str());
    }

    if (failures) {
        std::printf("\n%d drawing test(s) FAILED\n", failures);
        return 1;
    }
    std::printf("all drawing tests passed\n");
    return 0;
}
