#include <gtest/gtest.h>

#include <cstring>
#include <fstream>

#include "../../src/adapters/safetensors.h"
#include "gpuabi/memory.h"

using namespace gpuabi;

class SafetensorsTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create a simple test safetensors file
        create_test_file();
    }

    void TearDown() override {
        // Clean up test file
        std::remove(test_file_.c_str());
    }

    void create_test_file() {
        test_file_ = "/tmp/test_weights.safetensors";

        // Safetensors format:
        // 8 bytes: header length (little endian)
        // N bytes: JSON header
        // M bytes: tensor data

        // Create simple header with one tensor
        std::string header = R"({
            "weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}
        })";

        // Pad header to align data
        while (header.size() % 8 != 0) {
            header += ' ';
        }

        uint64_t header_size = header.size();

        // Create tensor data (4x4 float = 64 bytes)
        float tensor_data[16];
        for (int i = 0; i < 16; i++) {
            tensor_data[i] = static_cast<float>(i);
        }

        // Write file
        std::ofstream file(test_file_, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&header_size), 8);
        file.write(header.c_str(), header.size());
        file.write(reinterpret_cast<const char*>(tensor_data), 64);
        file.close();
    }

    std::string test_file_;
};

TEST_F(SafetensorsTest, OpenValidFile) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);
    EXPECT_TRUE(reader.is_open());
    reader.close();
    EXPECT_FALSE(reader.is_open());
}

TEST_F(SafetensorsTest, OpenNonexistentFile) {
    SafetensorsReader reader;
    EXPECT_NE(reader.open("/nonexistent/path.safetensors"), Status::OK);
    EXPECT_FALSE(reader.is_open());
}

TEST_F(SafetensorsTest, GetTensorNames) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    auto names = reader.get_tensor_names();
    ASSERT_EQ(names.size(), 1);
    EXPECT_EQ(names[0], "weight");
}

TEST_F(SafetensorsTest, GetTensorInfo) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    const TensorInfo* info = reader.get_tensor_info("weight");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->name, "weight");
    EXPECT_EQ(info->dtype, SafetensorsDtype::F32);
    ASSERT_EQ(info->shape.size(), 2);
    EXPECT_EQ(info->shape[0], 4);
    EXPECT_EQ(info->shape[1], 4);
    EXPECT_EQ(info->data_size, 64);
}

TEST_F(SafetensorsTest, GetTensorInfoNonexistent) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    const TensorInfo* info = reader.get_tensor_info("nonexistent");
    EXPECT_EQ(info, nullptr);
}

TEST_F(SafetensorsTest, GetTensorData) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    const void* data = reader.get_tensor_data("weight");
    ASSERT_NE(data, nullptr);

    const float* float_data = static_cast<const float*>(data);
    for (int i = 0; i < 16; i++) {
        EXPECT_FLOAT_EQ(float_data[i], static_cast<float>(i));
    }
}

TEST_F(SafetensorsTest, DtypeSizes) {
    EXPECT_EQ(dtype_size(SafetensorsDtype::F16), 2);
    EXPECT_EQ(dtype_size(SafetensorsDtype::BF16), 2);
    EXPECT_EQ(dtype_size(SafetensorsDtype::F32), 4);
    EXPECT_EQ(dtype_size(SafetensorsDtype::F64), 8);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I8), 1);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I16), 2);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I32), 4);
    EXPECT_EQ(dtype_size(SafetensorsDtype::I64), 8);
    EXPECT_EQ(dtype_size(SafetensorsDtype::U8), 1);
    EXPECT_EQ(dtype_size(SafetensorsDtype::BOOL), 1);
}

TEST_F(SafetensorsTest, ParseDtype) {
    EXPECT_EQ(parse_dtype("F16"), SafetensorsDtype::F16);
    EXPECT_EQ(parse_dtype("BF16"), SafetensorsDtype::BF16);
    EXPECT_EQ(parse_dtype("F32"), SafetensorsDtype::F32);
    EXPECT_EQ(parse_dtype("F64"), SafetensorsDtype::F64);
    EXPECT_EQ(parse_dtype("I8"), SafetensorsDtype::I8);
    EXPECT_EQ(parse_dtype("I32"), SafetensorsDtype::I32);
    EXPECT_EQ(parse_dtype("UNKNOWN"), SafetensorsDtype::F32);  // Default
}

// Test WeightLoader with mock memory pool
class WeightLoaderTest : public SafetensorsTest {
protected:
    void SetUp() override {
        SafetensorsTest::SetUp();
        pool_ = create_memory_pool(1024 * 1024);  // 1 MB pool
    }

    std::unique_ptr<MemoryPool> pool_;
};

TEST_F(WeightLoaderTest, LoadFile) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    EXPECT_TRUE(loader.has_weight("weight"));
    EXPECT_FALSE(loader.has_weight("nonexistent"));
}

TEST_F(WeightLoaderTest, GetWeight) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    WeightHandle handle = loader.get_weight("weight");
    EXPECT_NE(handle.buffer, 0);
    EXPECT_EQ(handle.size, 64);
    EXPECT_EQ(handle.dtype, static_cast<uint32_t>(SafetensorsDtype::F32));
}

TEST_F(WeightLoaderTest, GetWeightNames) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    auto names = loader.get_weight_names();
    ASSERT_EQ(names.size(), 1);
    EXPECT_EQ(names[0], "weight");
}

TEST_F(WeightLoaderTest, TotalSize) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    EXPECT_EQ(loader.get_total_size(), 64);
}

// Test with multiple tensors
class MultiTensorTest : public ::testing::Test {
protected:
    void SetUp() override {
        test_file_ = "/tmp/test_multi.safetensors";

        // Create header with multiple tensors (compact JSON, no newlines)
        // Note: Skipping __metadata__ as it contains string values
        std::string header =
            "{\"embed.weight\":{\"dtype\":\"F16\",\"shape\":[32000,4096],\"data_offsets\":[0,32]},"
            "\"layer.0.attention.q_proj.weight\":{\"dtype\":\"F16\",\"shape\":[4096,4096],\"data_"
            "offsets\":[32,64]},"
            "\"layer.0.attention.k_proj.weight\":{\"dtype\":\"F16\",\"shape\":[4096,4096],\"data_"
            "offsets\":[64,96]}}";

        while (header.size() % 8 != 0) {
            header += ' ';
        }

        uint64_t header_size = header.size();

        // Create dummy tensor data
        std::vector<char> tensor_data(96, 0);

        std::ofstream file(test_file_, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&header_size), 8);
        file.write(header.c_str(), header.size());
        file.write(tensor_data.data(), tensor_data.size());
        file.close();

        pool_ = create_memory_pool(1024 * 1024);
    }

    void TearDown() override { std::remove(test_file_.c_str()); }

    std::string test_file_;
    std::unique_ptr<MemoryPool> pool_;
};

TEST_F(MultiTensorTest, ParseMultipleTensors) {
    SafetensorsReader reader;
    ASSERT_EQ(reader.open(test_file_), Status::OK);

    auto names = reader.get_tensor_names();
    EXPECT_EQ(names.size(), 3);

    const TensorInfo* embed = reader.get_tensor_info("embed.weight");
    ASSERT_NE(embed, nullptr);
    EXPECT_EQ(embed->dtype, SafetensorsDtype::F16);
    ASSERT_EQ(embed->shape.size(), 2);
    EXPECT_EQ(embed->shape[0], 32000);
    EXPECT_EQ(embed->shape[1], 4096);
}

TEST_F(MultiTensorTest, LoadMultipleTensors) {
    WeightLoader loader;
    ASSERT_EQ(loader.load(test_file_, pool_.get()), Status::OK);

    EXPECT_TRUE(loader.has_weight("embed.weight"));
    EXPECT_TRUE(loader.has_weight("layer.0.attention.q_proj.weight"));
    EXPECT_TRUE(loader.has_weight("layer.0.attention.k_proj.weight"));
}
