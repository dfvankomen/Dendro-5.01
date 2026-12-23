// Array parameters: integer entries fill a float array; an int array still refuses floats.

#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

#include "param_reader.h"

int main() {
    int failed = 0;
    auto check = [&](const char* what, bool ok) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        failed += !ok;
    };
    std::istringstream text(
        "P_FLAT = [1, 2, 3]\n"
        "[box]\n"
        "whole = [-4, 0, 4]\nmixed = [-4, 0.5, 4]\nreal = [-4.0, 0.5, 4.0]\n"
        "words = [\"a\", \"b\", \"c\"]\nshort = [1, 2]\n");
    const toml::value root = toml::parse(text, "test.toml");
    using dendro_params::try_read_array;

    double d[3];
    auto reads = [&](const char* key, double a, double b, double c) {
        d[0] = d[1] = d[2] = 99.0;
        return try_read_array(root, "box", key, d) && d[0] == a && d[1] == b && d[2] == c;
    };
    check("integers into double", reads("whole", -4, 0, 4));
    check("mixed into double", reads("mixed", -4, 0.5, 4));
    check("floats into double", reads("real", -4, 0.5, 4));
    check("case-insensitive key", reads("WHOLE", -4, 0, 4));
    d[0] = 99.0;
    check("prefixed top-level key",
          try_read_array(root, "box", "FLAT", d, "", "P_") && d[0] == 1 && d[2] == 3);
    d[0] = 99.0;
    check("short array keeps the default", !try_read_array(root, "box", "short", d) && d[0] == 99.0);

    int n[3] = {9, 9, 9};
    check("integers into int", try_read_array(root, "box", "whole", n) && n[0] == -4 && n[2] == 4);
    auto refuses = [&](auto& out, const char* key) {
        try {
            try_read_array(root, "box", key, out);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    check("int refuses a float entry", refuses(n, "mixed"));
    check("double refuses strings", refuses(d, "words"));
    return failed;
}
