// Issue #17. Score cancellation before the mask can hide a stalled filter.
#include "daf_frontend.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>

static bool recovery(daf_frontend &fe, int before, int after, bool gap, float level, bool invert = false) {
    daf_reset(fe);
    constexpr int rate = 16000, change = 20 * rate, length = 40 * rate;
    std::mt19937 rng(17);
    std::vector<float> x(length), mic(length), error(length);
    for (int i = 0; i < length; ++i) {
        float sample = (float(rng()) / rng.max() - 0.5f) * 0.16f;
        if (gap && i >= 10 * rate && i < change) sample = 0;
        x[i] = sample * (i < change ? 1.f : level);
        const int delay = i < change ? before : after;
        if (delay >= 0 && i >= delay) mic[i] = (invert && i >= change ? -0.4f : 0.4f) * x[i - delay];
    }
    daf_process(fe, mic.data(), x.data(), length, error.data(), nullptr);
    double input = 0, residual = 0;
    for (int i = length - 5 * rate; i < length; ++i) {
        input += mic[i] * mic[i];
        residual += error[i] * error[i];
    }
    std::printf("delay %d -> %d, gap %d, level %.2g, final ERLE %.1f dB\n",
                before, after, gap, level, 10 * std::log10(input / (residual + 1e-30)));
    return residual < input * 0.01;  // >20 dB in final five seconds
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    if (!std::ifstream(argv[1])) return 77;
    dvqe_graph_model model;
    daf_frontend fe;
    if (!load_graph_model(argv[1], model, false) || !daf_init(fe, model)) return 1;

    // Quiet must preserve cold uncertainty and restore a depleted partition.
    float x[daf_frontend::M] = {}, mic[daf_frontend::M] = {}, e[daf_frontend::M];
    fe.P[0] = 1e-12f;
    x[0] = 1.f / 32768;
    daf_process(fe, mic, x, daf_frontend::M, e, nullptr);
    bool ok = fe.P[0] >= 1e-3f && fe.P[1] == daf_frontend::P_INIT;
    ok &= recovery(fe, 350, 4090, false, 1);
    ok &= recovery(fe, 4090, 350, true, 0.01f);
    ok &= recovery(fe, 4090, 350, false, 1, true);
    ok &= recovery(fe, -1, 350, false, 1);  // active reference, initially no echo
    free_graph_model(model);
    return ok ? 0 : 1;
}
