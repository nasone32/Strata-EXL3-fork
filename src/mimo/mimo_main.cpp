#include "strata/mimo/engine.hpp"

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    return strata::mimo::run(argc, argv);
}
