// gpuabi_tokenize: a line-oriented front-end to gpuabi's BPETokenizer, used by the
// Hugging Face `tokenizers` compatibility suite (tests/hf_compat) and handy for
// checking a tokenizer.json by hand.
//
// Usage:
//   gpuabi_tokenize <tokenizer.json> encode [--special]   (stdin: hex text, one per line)
//   gpuabi_tokenize <tokenizer.json> decode [--keep-special] (stdin: space-separated ids)
//
// Text is hex-encoded UTF-8 so that newlines, tabs and any byte survive the line
// protocol. encode prints space-separated ids; decode prints hex-encoded text.
// A line that fails prints "ERR <status>". Exit code 2 if the file does not load.

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../../src/adapters/tokenizer.h"

namespace {

bool hex_decode(const std::string& hex, std::string* out) {
    if (hex.size() % 2 != 0) return false;
    out->clear();
    for (size_t i = 0; i < hex.size(); i += 2) {
        unsigned int byte = 0;
        if (std::sscanf(hex.c_str() + i, "%2x", &byte) != 1) return false;
        out->push_back(static_cast<char>(byte));
    }
    return true;
}

std::string hex_encode(const std::string& s) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 0xF]);
    }
    return out;
}

int usage() {
    std::cerr << "usage: gpuabi_tokenize <tokenizer.json> encode [--special]\n"
                 "       gpuabi_tokenize <tokenizer.json> decode [--keep-special]\n";
    return 64;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string path = argv[1];
    const std::string mode = argv[2];
    if (mode != "encode" && mode != "decode") return usage();
    const std::string expected_flag = mode == "encode" ? "--special" : "--keep-special";
    bool flag = false;
    if (argc > 3) {
        if (argv[3] != expected_flag || argc > 4) return usage();
        flag = true;
    }

    gpuabi::BPETokenizer tok;
    gpuabi::Status st = tok.load(path);
    if (st != gpuabi::Status::OK) {
        std::cerr << "failed to load " << path << " (status " << static_cast<uint32_t>(st) << ")\n";
        return 2;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (mode == "encode") {
            std::string text;
            if (!hex_decode(line, &text)) {
                std::cout << "ERR bad-hex" << std::endl;
                continue;
            }
            std::vector<uint32_t> ids;
            st = tok.encode(text, &ids, /*add_special_tokens=*/flag);
            if (st != gpuabi::Status::OK) {
                std::cout << "ERR " << static_cast<uint32_t>(st) << std::endl;
                continue;
            }
            for (size_t i = 0; i < ids.size(); i++) {
                std::cout << (i ? " " : "") << ids[i];
            }
            std::cout << std::endl;
        } else {
            std::vector<uint32_t> ids;
            std::istringstream in(line);
            uint32_t id;
            while (in >> id) ids.push_back(id);
            std::string text;
            st = tok.decode(ids, &text, /*skip_special_tokens=*/!flag);
            if (st != gpuabi::Status::OK) {
                std::cout << "ERR " << static_cast<uint32_t>(st) << std::endl;
                continue;
            }
            std::cout << hex_encode(text) << std::endl;
        }
    }
    return 0;
}
