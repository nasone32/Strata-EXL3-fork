#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gguf {

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    int type = -1;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct File {
    std::string path;
    void* map = nullptr;
    size_t map_bytes = 0;
    size_t file_bytes = 0;
    std::map<std::string, Tensor> tensors;
    std::map<std::string, std::string> meta_str;
    std::map<std::string, double> meta_num;
    bool open(const std::string& path, std::string& err);
    const Tensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    ~File();
};

}
