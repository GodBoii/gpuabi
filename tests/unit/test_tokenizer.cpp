#include <gtest/gtest.h>

#include <fstream>

#include "../../src/adapters/tokenizer.h"

using namespace gpuabi;

class TokenizerTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create a simple test tokenizer.json file
        create_test_tokenizer();
    }

    void TearDown() override { std::remove(test_file_.c_str()); }

    void create_test_tokenizer() {
        test_file_ = "/tmp/test_tokenizer.json";

        // Create minimal tokenizer.json with a small vocabulary
        std::string json = R"({
            "version": "1.0",
            "model": {
                "type": "BPE",
                "vocab": {
                    "<s>": 1,
                    "</s>": 2,
                    "<unk>": 0,
                    "hello": 100,
                    "world": 101,
                    "Ġhello": 102,
                    "Ġworld": 103,
                    "h": 104,
                    "e": 105,
                    "l": 106,
                    "o": 107,
                    "w": 108,
                    "r": 109,
                    "d": 110
                },
                "merges": [
                    "h e",
                    "he l",
                    "hel l",
                    "hell o",
                    "w o",
                    "wo r",
                    "wor l",
                    "worl d"
                ]
            },
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 0, "content": "<unk>", "special": true}
            ]
        })";

        std::ofstream file(test_file_);
        file << json;
        file.close();
    }

    void write_merge_fixture(const std::string& merges) {
        std::ofstream file(test_file_);
        file << R"({"model":{"type":"BPE","vocab":{"A":3,"B":4,"C":5,"AB":19,"BC":20},"merges":)"
             << merges << "}}";
    }

    void write_added_token_fixture() {
        std::ofstream file(test_file_);
        file << R"({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>":0,"<s>":1,"</s>":2,"A":3,"B":4,"C":5,
                          "<":6,">":7,"s":8,"<|im":9,"<|im_start|>":10,"AB":19,"BC":20},
                "merges": ["A B", "B C"]
            },
            "added_tokens": [
                {"id":0,"content":"<unk>","special":true},
                {"id":1,"content":"<s>","special":true},
                {"id":2,"content":"</s>","special":true},
                {"id":9,"content":"<|im","special":true},
                {"id":10,"content":"<|im_start|>","special":true}
            ]
        })";
    }

    std::string test_file_;
};

TEST_F(TokenizerTest, LoadTokenizer) {
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);
    EXPECT_GT(tokenizer.get_vocab_size(), 0);
}

TEST_F(TokenizerTest, MergeFormatsPreserveRanks) {
    for (const auto& merges : {R"(["A B","B C"])", R"([["A", "B"], ["B", "C"]])",
                               R"(["A B", ["B", "C"]])", R"([["\u0041", "B"], ["B", "C"]])"}) {
        SCOPED_TRACE(merges);
        write_merge_fixture(merges);
        BPETokenizer tokenizer;
        ASSERT_EQ(tokenizer.load(test_file_), Status::OK);
        std::vector<uint32_t> tokens;
        ASSERT_EQ(tokenizer.encode("ABC", &tokens, false), Status::OK);
        EXPECT_EQ(tokens, (std::vector<uint32_t>{19, 5}));
    }
    for (const auto& merges : {R"(["B C","A B"])", R"([["B","C"],["A","B"]])"}) {
        SCOPED_TRACE(merges);
        write_merge_fixture(merges);
        BPETokenizer tokenizer;
        ASSERT_EQ(tokenizer.load(test_file_), Status::OK);
        std::vector<uint32_t> tokens;
        ASSERT_EQ(tokenizer.encode("ABC", &tokens, false), Status::OK);
        EXPECT_EQ(tokens, (std::vector<uint32_t>{3, 20}));
    }
    write_merge_fixture("[]");
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);
    std::vector<uint32_t> tokens;
    ASSERT_EQ(tokenizer.encode("ABC", &tokens, false), Status::OK);
    EXPECT_EQ(tokens, (std::vector<uint32_t>{3, 4, 5}));
}

TEST_F(TokenizerTest, RejectMalformedMerges) {
    for (const auto& merges :
         {"null", R"(["A B", null])", R"(["A B", {}])", R"([["A"]])", R"([["A","B","C"]])",
          R"([["A",2]])", R"(["ABC"])", R"(["A B" "B C"])", R"(["A B",])", R"([["A","B"])",
          R"([["A" "B"]])", R"([["A",""]])"}) {
        SCOPED_TRACE(merges);
        write_merge_fixture(merges);
        BPETokenizer tokenizer;
        EXPECT_EQ(tokenizer.load(test_file_), Status::INVALID_REQUEST);
    }
}

TEST_F(TokenizerTest, EncodeAddedTokensInTextOrder) {
    write_added_token_fixture();
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    const std::vector<std::pair<std::string, std::vector<uint32_t>>> cases = {
        {"A<s>B</s>C", {3, 1, 4, 2, 5}},
        {"A</s>B<s>C", {3, 2, 4, 1, 5}},
        {"<s></s><s>", {1, 2, 1}},
        {"AB<s>BC", {19, 1, 20}},
        {"A<s>B<s>C</s>", {3, 1, 4, 1, 5, 2}},
        {"ABC", {19, 5}},
        {"", {}},
    };
    for (const auto& [text, ids] : cases) {
        SCOPED_TRACE(text);
        for (bool add_special_tokens : {false, true}) {
            SCOPED_TRACE(add_special_tokens);
            std::vector<uint32_t> tokens;
            auto expected = ids;
            if (add_special_tokens) {
                expected.insert(expected.begin(), tokenizer.get_bos_id());
            }
            ASSERT_EQ(tokenizer.encode(text, &tokens, add_special_tokens), Status::OK);
            EXPECT_EQ(tokens, expected);
        }
    }
}

TEST_F(TokenizerTest, EncodeLongestAddedToken) {
    write_added_token_fixture();
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);
    std::vector<uint32_t> tokens;
    ASSERT_EQ(tokenizer.encode("A<|im_start|><|imB", &tokens, false), Status::OK);
    EXPECT_EQ(tokens, (std::vector<uint32_t>{3, 10, 9, 4}));
    ASSERT_EQ(tokenizer.encode("A<|imB<|im_start|>", &tokens, false), Status::OK);
    EXPECT_EQ(tokens, (std::vector<uint32_t>{3, 9, 4, 10}));
}

TEST_F(TokenizerTest, LoadNonexistentFile) {
    BPETokenizer tokenizer;
    EXPECT_NE(tokenizer.load("/nonexistent/tokenizer.json"), Status::OK);
}

TEST_F(TokenizerTest, SpecialTokenIds) {
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    EXPECT_EQ(tokenizer.get_bos_id(), 1);
    EXPECT_EQ(tokenizer.get_eos_id(), 2);
    EXPECT_EQ(tokenizer.get_unk_id(), 0);
}

TEST_F(TokenizerTest, EncodeSimple) {
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    std::vector<uint32_t> tokens;
    ASSERT_EQ(tokenizer.encode("hello", &tokens, true), Status::OK);

    // Should start with BOS token
    ASSERT_GT(tokens.size(), 0);
    EXPECT_EQ(tokens[0], tokenizer.get_bos_id());
}

TEST_F(TokenizerTest, EncodeWithoutSpecialTokens) {
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    std::vector<uint32_t> tokens;
    ASSERT_EQ(tokenizer.encode("hello", &tokens, false), Status::OK);

    // Should NOT start with BOS token
    ASSERT_GT(tokens.size(), 0);
    EXPECT_NE(tokens[0], tokenizer.get_bos_id());
}

TEST_F(TokenizerTest, DecodeEmpty) {
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    std::string text;
    ASSERT_EQ(tokenizer.decode({}, &text, true), Status::OK);
    EXPECT_TRUE(text.empty());
}

TEST_F(TokenizerTest, DecodeSkipSpecial) {
    BPETokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    std::string text;
    std::vector<uint32_t> tokens = {1, 100, 2};  // <s> hello </s>
    ASSERT_EQ(tokenizer.decode(tokens, &text, true), Status::OK);

    // Should not contain special tokens
    EXPECT_EQ(text, "hello");
}

TEST_F(TokenizerTest, CreateTokenizerFromPath) {
    auto tokenizer = create_tokenizer(test_file_);
    ASSERT_NE(tokenizer, nullptr);
    EXPECT_GT(tokenizer->get_vocab_size(), 0);
}

TEST_F(TokenizerTest, CreateTokenizerNonexistent) {
    auto tokenizer = create_tokenizer("/nonexistent/path.json");
    EXPECT_EQ(tokenizer, nullptr);
}

// Test SentencePiece tokenizer placeholder
class SentencePieceTest : public ::testing::Test {
protected:
    void SetUp() override {
        test_file_ = "/tmp/test.model";
        // Create empty file
        std::ofstream file(test_file_);
        file << "placeholder";
        file.close();
    }

    void TearDown() override { std::remove(test_file_.c_str()); }

    std::string test_file_;
};

TEST_F(SentencePieceTest, LoadPlaceholder) {
    SentencePieceTokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);
    EXPECT_EQ(tokenizer.get_vocab_size(), 32000);  // LLaMA default
}

TEST_F(SentencePieceTest, EncodePlaceholder) {
    SentencePieceTokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    std::vector<uint32_t> tokens;
    ASSERT_EQ(tokenizer.encode("hello", &tokens, true), Status::OK);

    // Should have BOS + characters
    EXPECT_EQ(tokens.size(), 6);  // BOS + 5 characters
    EXPECT_EQ(tokens[0], tokenizer.get_bos_id());
}

TEST_F(SentencePieceTest, DecodePlaceholder) {
    SentencePieceTokenizer tokenizer;
    ASSERT_EQ(tokenizer.load(test_file_), Status::OK);

    // Encode then decode
    std::vector<uint32_t> tokens;
    ASSERT_EQ(tokenizer.encode("hello", &tokens, false), Status::OK);

    std::string decoded;
    ASSERT_EQ(tokenizer.decode(tokens, &decoded, false), Status::OK);
    EXPECT_EQ(decoded, "hello");
}
