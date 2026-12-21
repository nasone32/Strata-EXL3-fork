#pragma once

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program {

class ServeReader {
public:
    struct Request {
        explicit Request(uint64_t seq) : sequence(seq) {}
        const uint64_t sequence;
        std::atomic<uint64_t> stop{0}, batch_stop{0};
        std::atomic<int> yield{-1};
        bool stopped() const { return stop.load() > sequence || batch_stop.load() > sequence; }
        bool slot_stopped() const { return batch_stop.load() > sequence; }
    };
    explicit ServeReader(size_t slots) : slots_(slots) {}

    void push(std::string line) {
        const uint64_t seq = ++sequence_;
        const std::string_view text(line);
        if (text == "STOP") {
            if (latest_) latest_->stop.store(seq);
            return;
        }
        if (text.starts_with("BSTOP ") || text.starts_with("BYIELD ")) {
            const bool stop = text[1] == 'S';
            const int b = slot(text.substr(stop ? 6 : 7));
            if (b >= 0) {
                if (stop && slots_[b]) slots_[b]->batch_stop.store(seq);
                if (!stop && latest_ && (admitting_ < 0 || admitting_ == b)) latest_->yield.store(b);
            }
            return;
        }
        auto request = std::make_shared<Request>(seq);
        const bool batch = text.starts_with("BGEN ") || text.starts_with("BGENI ");
        if (batch || text.starts_with("GEN ") || text.starts_with("GENI ")) {
            latest_ = request;
            admitting_ = batch ? slot(text.substr(text[4]=='I' ? 6 : 5), true) : -1;
            if (admitting_ >= 0) slots_[admitting_] = request;
        }
        std::lock_guard lock(mu_);
        queue_.push_back({std::move(line),std::move(request)});
        cv_.notify_one();
    }
    void close() {
        std::lock_guard lock(mu_);
        eof_ = true;
        cv_.notify_one();
    }
    bool pop(std::string& line, bool wait) {
        std::unique_lock lock(mu_);
        if (wait) cv_.wait(lock,[&]{return eof_ || !queue_.empty();});
        if (queue_.empty()) return false;
        line = std::move(queue_.front().line);
        current = std::move(queue_.front().request);
        queue_.pop_front();
        return true;
    }
    std::shared_ptr<Request> current;
private:
    int slot(std::string_view text, bool admission=false) const {
        int b = -1;
        const auto end = text.data()+text.size();
        const auto [p, ec] = std::from_chars(text.data(),end,b);
        if (ec != std::errc{} || b<0 || (size_t)b>=slots_.size()) return -1;
        if (admission ? (p==end || (*p!=' ' && *p!='\t')) : p!=end) return -1;
        return b;
    }
    struct Command { std::string line; std::shared_ptr<Request> request; };
    uint64_t sequence_ = 0;
    int admitting_ = -1;
    std::shared_ptr<Request> latest_;
    std::vector<std::shared_ptr<Request>> slots_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Command> queue_;
    bool eof_ = false;
};
}
