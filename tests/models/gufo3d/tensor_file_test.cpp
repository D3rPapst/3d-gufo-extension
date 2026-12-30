// CPU test of the safetensors header checks in src/models/gufo3d/tensor_file.cpp: a valid file
// opens and reads back; data_offsets that is not an array of two numbers (an object with two
// members also has size 2), offsets in the wrong order or past the end, and a non-array shape are
// refused with an error instead of reading an empty array.
// Written with AI assistance (Claude Code).
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/gufo3d/tensor_file.hpp"

namespace fs = std::filesystem;
using gufo::models::gufo3d::TensorFile;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// Header JSON + 8 bytes of data (two F32 values 1.5, -2).
fs::path Write(const fs::path& dir, const std::string& name, const std::string& header) {
    const fs::path path = dir / name;
    std::ofstream f(path, std::ios::binary);
    const std::uint64_t size = header.size();
    f.write(reinterpret_cast<const char*>(&size), 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    const float data[2] = {1.5f, -2.f};
    f.write(reinterpret_cast<const char*>(data), sizeof(data));
    return path;
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("gufo3d_tensor_file_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    {
        TensorFile ok;
        std::string error;
        Expect(ok.Open(Write(dir, "ok.safetensors", R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})"), &error),
               "valid file opens: " + error);
        std::vector<float> v;
        Expect(ok.ReadF32("t", 2, &v, &error) && v.size() == 2 && v[0] == 1.5f && v[1] == -2.f, "valid file reads back: " + error);
    }
    const char* bad[][2] = {
        {"object.safetensors", R"({"t":{"dtype":"F32","shape":[2],"data_offsets":{"a":0,"b":8}}})"},
        {"one.safetensors", R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[8]}})"},
        {"three.safetensors", R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8,8]}})"},
        {"order.safetensors", R"({"t":{"dtype":"F32","shape":[0],"data_offsets":[8,0]}})"},
        {"past.safetensors", R"({"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})"},
        {"shape.safetensors", R"({"t":{"dtype":"F32","shape":{"a":2},"data_offsets":[0,8]}})"},
    };
    for (const auto& [name, header] : bad) {
        TensorFile f;
        std::string error;
        const bool opened = f.Open(Write(dir, name, header), &error);
        Expect(!opened && !error.empty(), std::string(name) + " refused (" + error + ")");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "tensor_file_test: ok\n";
    return 0;
}
