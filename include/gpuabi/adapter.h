#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gpuabi/abi.h"
#include "gpuabi/kernel.h"

namespace gpuabi {

// ============================================================================
// Model Specification
// ============================================================================

enum class ModelType : uint32_t {
    DECODER_ONLY = 0,
    ENCODER_DECODER = 1,
};

enum class ActivationType : uint32_t {
    GELU = 0,
    SILU = 1,  // SwiGLU
    RELU = 2,
};

enum class NormType : uint32_t {
    LAYER_NORM = 0,
    RMS_NORM = 1,
};

enum class PositionEmbedType : uint32_t {
    ABSOLUTE = 0,
    ROTARY = 1,  // RoPE
    ALIBI = 2,
};

enum class AttentionType : uint32_t {
    MULTI_HEAD = 0,
    GROUPED_QUERY = 1,  // GQA
    MULTI_QUERY = 2,    // MQA
};

struct ModelSpec {
    // Identity
    char model_family[64];   // e.g., "llama", "mistral", "qwen"
    char model_variant[64];  // e.g., "7b", "13b", "70b"
    uint32_t model_version;

    // Architecture
    ModelType model_type;
    uint32_t num_layers;
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
    uint32_t num_attention_heads;
    uint32_t num_kv_heads;  // For GQA/MQA
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;

    // Components
    ActivationType activation;
    NormType norm_type;
    PositionEmbedType position_embed;
    AttentionType attention_type;

    // Precision
    uint32_t dtype_mask;  // Supported dtypes (FP16, BF16, etc.)

    // Memory
    uint32_t kv_page_size;  // Tokens per KV cache page
    float eps;              // Normalization epsilon

    // RoPE parameters (if applicable)
    float rope_theta;
    float rope_scaling_factor;
};

// ============================================================================
// Shape Class
// ============================================================================

struct ShapeClass {
    uint32_t shape_class_id;
    uint32_t min_seq_len;
    uint32_t max_seq_len;
    uint32_t min_batch_size;
    uint32_t max_batch_size;
    uint32_t plan_id;  // Associated execution plan
};

// ============================================================================
// Execution Plan
// ============================================================================

enum class PlanStageType : uint32_t {
    EMBED = 0,
    ATTENTION_PREFILL = 1,
    ATTENTION_DECODE = 2,
    MLP = 3,
    NORM = 4,
    LM_HEAD = 5,
    SAMPLE = 6,
};

struct PlanStage {
    PlanStageType stage_type;
    KernelId kernel_id;
    uint32_t layer_idx;  // Which layer (0 for non-layer ops)
    uint32_t flags;
};

struct ExecutionPlan {
    uint32_t plan_id;
    uint32_t num_stages;
    std::vector<PlanStage> stages;
};

// ============================================================================
// Weight Handle
// ============================================================================

struct WeightHandle {
    BufferHandle buffer;
    size_t offset;
    size_t size;
    uint32_t dtype;  // FP16, BF16, INT8, etc.
};

struct LayerWeights {
    // Attention
    WeightHandle q_proj;
    WeightHandle k_proj;
    WeightHandle v_proj;
    WeightHandle o_proj;

    // MLP
    WeightHandle gate_proj;  // For SwiGLU
    WeightHandle up_proj;
    WeightHandle down_proj;

    // Norms
    WeightHandle input_norm;
    WeightHandle post_attn_norm;
};

struct ModelWeights {
    // Embeddings
    WeightHandle token_embed;
    WeightHandle position_embed;  // Optional

    // Layers
    std::vector<LayerWeights> layers;

    // Output
    WeightHandle output_norm;
    WeightHandle lm_head;
};

// ============================================================================
// Model Adapter Interface
// ============================================================================

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;

    // Load model from path (e.g., HuggingFace format, safetensors)
    virtual Status load(const std::string& path) = 0;

    // Get model specification
    virtual const ModelSpec& get_spec() const = 0;

    // Get available shape classes
    virtual std::vector<ShapeClass> get_shape_classes() const = 0;

    // Get execution plan for a shape class
    virtual const ExecutionPlan* get_plan(uint32_t shape_class_id) const = 0;

    // Get weight handles (must be called after load)
    virtual const ModelWeights& get_weights() const = 0;

    // Tokenizer interface
    virtual Status tokenize(const std::string& text, std::vector<uint32_t>* tokens) const = 0;
    virtual Status detokenize(const std::vector<uint32_t>& tokens, std::string* text) const = 0;

    // Get special token IDs
    virtual uint32_t get_bos_token_id() const = 0;
    virtual uint32_t get_eos_token_id() const = 0;
    virtual uint32_t get_pad_token_id() const = 0;
};

// ============================================================================
// Adapter Registry
// ============================================================================

using AdapterFactory = std::function<std::unique_ptr<ModelAdapter>()>;

class AdapterRegistry {
public:
    static AdapterRegistry& instance();

    void register_adapter(const std::string& model_family, AdapterFactory factory);
    std::unique_ptr<ModelAdapter> create_adapter(const std::string& model_family) const;
    std::vector<std::string> list_adapters() const;

private:
    AdapterRegistry() = default;
    std::unordered_map<std::string, AdapterFactory> adapters_;
};

// Helper macro to register adapters
#define REGISTER_ADAPTER(family, AdapterClass)                          \
    static bool _registered_##AdapterClass = []() {                     \
        AdapterRegistry::instance().register_adapter(                   \
            family, []() { return std::make_unique<AdapterClass>(); }); \
        return true;                                                    \
    }()

}  // namespace gpuabi
