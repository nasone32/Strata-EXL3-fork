#include "strata/program/serve_reader.hpp"
#include <cassert>
#include <thread>

int main() {
    strata::program::ServeReader reader(2);
    std::string line;
    reader.push("STOP");
    reader.push("GEN 8 1");
    reader.push("BYIELD 1");
    reader.push("STOP");
    reader.push("GENI 8 x 2");
    assert(reader.pop(line,true) && reader.current->stopped());
    assert(reader.current->yield.exchange(-1) == 1);
    assert(reader.pop(line,false) && !reader.current->stopped());
    assert(reader.current->yield == -1);
    reader.push("BGEN 0 8 1");
    reader.push("BGENI 1 8 x 2");
    reader.push("BYIELD 0");
    reader.push("BSTOP 0");
    reader.push("BGEN 0 8 3");
    reader.push("BSTOP 0x");
    assert(reader.pop(line,true) && reader.current->slot_stopped());
    assert(reader.pop(line,true) && !reader.current->stopped() && reader.current->yield == -1);
    auto other = reader.current;
    assert(reader.pop(line,true) && !reader.current->stopped());
    reader.push("BSTOP 1");
    assert(other->slot_stopped() && !reader.current->stopped());
    std::thread producer([&] {
        for (int i=0; i<10000; ++i) {
            reader.push("BGEN 0 4 1");
            if (i%2) reader.push("BSTOP 0");
        }
        reader.close();
    });
    for (int i=0; i<10000; ++i) {
        assert(reader.pop(line,true));
        auto prev = reader.current;
        if (i%2) {
            while (!prev->stopped()) std::this_thread::yield();
        } else assert(!prev->stopped());
    }
    assert(!reader.pop(line,true));
    producer.join();
}
