// Models of shell elements (Deck::thin()): static steps, natural frequencies and buckling, solved directly.
#pragma once
#include "job.hpp"

#include <string>

namespace fs {

struct ThinOpts {
    std::string json, write_u, write_vm, write_modes, write_dat;
    bool negative = false;    // buckling factors of the reversed load too
    bool set_threads = false; // choose the number of threads by the size of the model
    double t_read = 0;
    bool last = false;       // the process ends after this run: nothing is freed
};

// Reads nothing, writes the result file of the job and the files of the options; throws like the other solvers.
void solve_thin(const Deck &d, Job &job, const ThinOpts &o);

} // namespace fs
