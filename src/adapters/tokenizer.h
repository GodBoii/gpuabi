#pragma once

#include "gpuabi/abi.h"
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace gpuabi {

// Tokenizer interface
class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    // Load tokenizer from path (tokenizer.json or tokenizer.model)
    virtual Status load(const std::string& path) = 0;

    // Encode text to token IDs
    virtual Status encode(const std::string& text,
                          std::vector<uint32_t>* tokens,
                          bool add_special_tokens = true) const = 0;

    // Decode token IDs to text
    virtual Status decode(const std::vector<uint32_t>& tokens,
                          std::string* text,
                          bool skip_special_tokens = true) const = 0;

    // Special token IDs
    virtual uint32_t get_bos_id() const = 0;
    virtual uint32_t get_eos_id() const = 0;
    virtual uint32_t get_pad_id() const = 0;
    virtual uint32_t get_unk_id() const = 0;

    // Vocabulary size
    virtual size_t get_vocab_size() const = 0;
};

// BPE Tokenizer (supports HuggingFace tokenizer.json format)
class BPETokenizer : public Tokenizer {
public:
    BPETokenizer() = default;
    ~BPETokenizer() override = default;

    Status load(const std::string& path) override;

    Status encode(const std::string& text,
                  std::vector<uint32_t>* tokens,
                  bool add_special_tokens = true) const override;

    Status decode(const std::vector<uint32_t>& tokens,
                  std::string* text,
                  bool skip_special_tokens = true) const override;

    uint32_t get_bos_id() const override { return bos_id_; }
    uint32_t get_eos_id() const override { return eos_id_; }
    uint32_t get_pad_id() const override { return pad_id_; }
    uint32_t get_unk_id() const override { return unk_id_; }

    size_t get_vocab_size() const override { return vocab_.size(); }

private:
    // Internal encoding step
    void bpe_encode(const std::string& word, std::vector<uint32_t>* tokens) const;

    // Pre-tokenization (split by whitespace/punctuation)
    std::vector<std::string> pre_tokenize(const std::string& text) const;

    // Vocabulary: token string -> token ID
    std::unordered_map<std::string, uint32_t> vocab_;

    // Reverse vocabulary: token ID -> token string
    std::vector<std::string> id_to_token_;

    // BPE merge rules: (token1, token2) -> merged_token
    // Stored as sorted list for priority
    std::vector<std::pair<std::string, std::string>> merges_;

    // Merge priority lookup
    std::unordered_map<std::string, int> merge_ranks_;

    // Special tokens
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    uint32_t pad_id_ = 0;
    uint32_t unk_id_ = 0;

    // Added tokens (e.g., <|im_start|>)
    std::unordered_map<std::string, uint32_t> added_tokens_;

    bool loaded_ = false;
};

// SentencePiece tokenizer (placeholder for future implementation)
class SentencePieceTokenizer : public Tokenizer {
public:
    SentencePieceTokenizer() = default;
    ~SentencePieceTokenizer() override = default;

    Status load(const std::string& path) override;

    Status encode(const std::string& text,
                  std::vector<uint32_t>* tokens,
                  bool add_special_tokens = true) const override;

    Status decode(const std::vector<uint32_t>& tokens,
                  std::string* text,
                  bool skip_special_tokens = true) const override;

    uint32_t get_bos_id() const override { return bos_id_; }
    uint32_t get_eos_id() const override { return eos_id_; }
    uint32_t get_pad_id() const override { return pad_id_; }
    uint32_t get_unk_id() const override { return unk_id_; }

    size_t get_vocab_size() const override { return vocab_size_; }

private:
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    uint32_t pad_id_ = 0;
    uint32_t unk_id_ = 0;
    size_t vocab_size_ = 0;
    bool loaded_ = false;
};

// Factory function to create tokenizer based on file type
std::unique_ptr<Tokenizer> create_tokenizer(const std::string& path);

} // namespace gpuabi
