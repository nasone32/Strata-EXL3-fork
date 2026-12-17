#include "hipblaslt_tuning.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

using strata::prefill::hipblaslt::TuningTable;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-tuning-header-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

bool load(const fs::path& dir, const std::string& file_arch, int file_version, const std::string& runtime_arch,
          int runtime_version, std::string& err, size_t& rows) {
    const fs::path path = dir / ("case-" + file_arch + "-" + std::to_string(file_version) + "-" + runtime_arch +
                                 "-" + std::to_string(runtime_version) + ".txt");
    {
        std::ofstream out(path);
        out << "# solution IDs are scoped to this hipBLASLt version and device architecture\n"
            << "STRATA_HIPBLASLT_TUNING_V1 " << file_arch << " " << file_version << "\n"
            << "bf16 1 2560 1 4096 110508\n"
            << "bf16 2560 320 2560 8192 135699\n";
        if (!out) {
            err = "cannot write the synthetic table at " + path.string();
            rows = 0;
            return false;
        }
    }
    TuningTable table;
    const bool ok = table.load(path.string(), runtime_arch, runtime_version, err);
    rows = table.rows().size();
    std::error_code ignored;
    fs::remove(path, ignored);
    return ok;
}

struct Expect {
    const char* file_arch;
    int file_version;
    const char* runtime_arch;
    int runtime_version;
    bool accept;
    const char* why;
};

}

int main() {
    TempDir dir;
    const Expect cases[] = {
        {"gfx1201", 100500, "gfx1201", 100500, true, "exact match"},
        {"gfx1200", 100500, "gfx1200", 100500, true, "exact match"},
        {"gfx1201", 100500, "gfx1200", 100500, true, "RDNA4 sibling: gfx1201 table on a card reporting gfx1200"},
        {"gfx1200", 100500, "gfx1201", 100500, true, "RDNA4 sibling, symmetric direction"},
        {"gfx1201", 100202, "gfx1201", 100500, false, "the version gate rejects on its own"},
        {"gfx1200", 100202, "gfx1201", 100500, false, "cross-family and wrong version"},
        {"gfx1100", 100202, "gfx1201", 100202, false, "RDNA3 table on RDNA4"},
        {"gfx1201", 100202, "gfx1100", 100202, false, "RDNA4 table on RDNA3"},
        {"gfx1100", 100202, "gfx1101", 100202, true, "RDNA3 siblings share the family rule"},
        {"gfx1102", 100202, "gfx1101", 100202, true, "RDNA3 siblings, the third member of the set"},
        {"gfx1030", 100202, "gfx1201", 100202, false, "RDNA2 table on RDNA4"},
        {"gfx1010", 100202, "gfx1030", 100202, false, "RDNA1 table on RDNA2: a shared prefix is not a family"},
        {"gfx1030", 100202, "gfx1010", 100202, false, "RDNA2 table on RDNA1, symmetric direction"},
    };
    int failures = 0;
    for (const auto& c : cases) {
        std::string err;
        size_t rows = 0;
        const bool ok = load(dir.path, c.file_arch, c.file_version, c.runtime_arch, c.runtime_version, err, rows);
        const bool good = ok == c.accept && (!ok || rows == 2);
        if (!good) ++failures;
        std::printf("%s %s/%d vs %s/%d rows=%zu  %s\n", good ? "ok  " : "FAIL", c.file_arch, c.file_version,
                    c.runtime_arch, c.runtime_version, rows, c.why);
        if (!ok) std::printf("      err: %s\n", err.c_str());
    }
    const int total = int(sizeof(cases) / sizeof(cases[0]));
    std::printf("tuning_header_arch_family_test: %d cases, %d failures\n", total, failures);
    return failures == 0 ? 0 : 1;
}