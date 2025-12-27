#include "gpuabi/adapter.h"
#include <fstream>
#include <cstring>

namespace gpuabi {

// ============================================================================
// LLaMA Model Adapter
// ============================================================================

class LlamaAdapter : public ModelAdapter {
public:
    LlamaAdapter() {
        std::memset(&spec_, 0, sizeof(spec_));
    }

    Status load(const std::string& path) override {
        model_path_ = path;

        // TODO: Load config.json
        // TODO: Load tokenizer.json
        // TODO: Load safetensors weights

        // For now, set up LLaMA-2 7B defaults
        std::strcpy(spec_.model_family, "llama");
        std::strcpy(spec_.model_variant, "7b");
        spec_.model_version = 2;

        spec_.model_type = ModelType::DECODER_ONLY;
        spec_.num_layers = 32;
        spec_.hidden_dim = 4096;
        spec_.intermediate_dim = 11008;
        spec_.num_attention_heads = 32;
        spec_.num_kv_heads = 32;  // LLaMA-2 7B uses MHA
        spec_.head_dim = 128;
        spec_.vocab_size = 32000;
        spec_.max_seq_len = 4096;

        spec_.activation = ActivationType::SILU;
        spec_.norm_type = NormType::RMS_NORM;
        spec_.position_embed = PositionEmbedType::ROTARY;
        spec_.attention_type = AttentionType::MULTI_HEAD;

        spec_.dtype_mask = 0x03;  // FP16 + BF16
        spec_.kv_page_size = 16;
        spec_.eps = 1e-5f;
        spec_.rope_theta = 10000.0f;
        spec_.rope_scaling_factor = 1.0f;

        // Set up shape classes
        setup_shape_classes();

        // Set up execution plans
        setup_plans();

        loaded_ = true;
        return Status::OK;
    }

    const ModelSpec& get_spec() const override {
        return spec_;
    }

    std::vector<ShapeClass> get_shape_classes() const override {
        return shape_classes_;
    }

    const ExecutionPlan* get_plan(uint32_t shape_class_id) const override {
        for (const auto& plan : plans_) {
            if (plan.plan_id == shape_class_id) {
                return &plan;
            }
        }
        return nullptr;
    }

    const ModelWeights& get_weights() const override {
        return weights_;
    }

    Status tokenize(const std::string& text, std::vector<uint32_t>* tokens) const override {
        // TODO: Implement SentencePiece tokenization
        // For now, just return placeholder tokens
        tokens->clear();
        tokens->push_back(get_bos_token_id());

        // Dummy tokenization: each character = one token
        for (char c : text) {
            tokens->push_back(static_cast<uint32_t>(c) + 100);
        }

        return Status::OK;
    }

    Status detokenize(const std::vector<uint32_t>& tokens, std::string* text) const override {
        // TODO: Implement SentencePiece detokenization
        text->clear();
        for (uint32_t token : tokens) {
            if (token == get_bos_token_id() || token == get_eos_token_id()) {
                continue;
            }
            if (token >= 100 && token < 356) {  // Reverse of dummy tokenization
                text->push_back(static_cast<char>(token - 100));
            }
        }
        return Status::OK;
    }

    uint32_t get_bos_token_id() const override { return 1; }
    uint32_t get_eos_token_id() const override { return 2; }
    uint32_t get_pad_token_id() const override { return 0; }

private:
    void setup_shape_classes() {
        // Shape class 0: Short sequences (prefill-heavy)
        {
            ShapeClass sc = {};
            sc.shape_class_id = 0;
            sc.min_seq_len = 1;
            sc.max_seq_len = 512;
            sc.min_batch_size = 1;
            sc.max_batch_size = 64;
            sc.plan_id = 0;
            shape_classes_.push_back(sc);
        }

        // Shape class 1: Medium sequences
        {
            ShapeClass sc = {};
            sc.shape_class_id = 1;
            sc.min_seq_len = 512;
            sc.max_seq_len = 2048;
            sc.min_batch_size = 1;
            sc.max_batch_size = 32;
            sc.plan_id = 1;
            shape_classes_.push_back(sc);
        }

        // Shape class 2: Long sequences
        {
            ShapeClass sc = {};
            sc.shape_class_id = 2;
            sc.min_seq_len = 2048;
            sc.max_seq_len = 4096;
            sc.min_batch_size = 1;
            sc.max_batch_size = 8;
            sc.plan_id = 2;
            shape_classes_.push_back(sc);
        }
    }

    void setup_plans() {
        // All plans share the same kernel structure for LLaMA
        // The difference is in launch parameters

        for (uint32_t plan_id = 0; plan_id < 3; plan_id++) {
            ExecutionPlan plan;
            plan.plan_id = plan_id;

            // Embedding
            {
                PlanStage stage;
                stage.stage_type = PlanStageType::EMBED;
                stage.kernel_id = KernelId::EMBED_FP16;
                stage.layer_idx = 0;
                stage.flags = 0;
                plan.stages.push_back(stage);
            }

            // For each layer
            for (uint32_t layer = 0; layer < spec_.num_layers; layer++) {
                // Input norm
                {
                    PlanStage stage;
                    stage.stage_type = PlanStageType::NORM;
                    stage.kernel_id = KernelId::RMSNORM_FP16;
                    stage.layer_idx = layer;
                    stage.flags = 0;
                    plan.stages.push_back(stage);
                }

                // Attention (prefill or decode based on request)
                {
                    PlanStage stage;
                    stage.stage_type = PlanStageType::ATTENTION_PREFILL;
                    stage.kernel_id = KernelId::ATTN_PREFILL_FP16;
                    stage.layer_idx = layer;
                    stage.flags = 0;
                    plan.stages.push_back(stage);
                }

                // Post-attention norm
                {
                    PlanStage stage;
                    stage.stage_type = PlanStageType::NORM;
                    stage.kernel_id = KernelId::RMSNORM_FP16;
                    stage.layer_idx = layer;
                    stage.flags = 1;  // Post-attention flag
                    plan.stages.push_back(stage);
                }

                // MLP
                {
                    PlanStage stage;
                    stage.stage_type = PlanStageType::MLP;
                    stage.kernel_id = KernelId::MLP_SWIGLU_FP16;
                    stage.layer_idx = layer;
                    stage.flags = 0;
                    plan.stages.push_back(stage);
                }
            }

            // Final norm
            {
                PlanStage stage;
                stage.stage_type = PlanStageType::NORM;
                stage.kernel_id = KernelId::RMSNORM_FP16;
                stage.layer_idx = spec_.num_layers;
                stage.flags = 0;
                plan.stages.push_back(stage);
            }

            // LM head
            {
                PlanStage stage;
                stage.stage_type = PlanStageType::LM_HEAD;
                stage.kernel_id = KernelId::LM_HEAD_FP16;
                stage.layer_idx = 0;
                stage.flags = 0;
                plan.stages.push_back(stage);
            }

            // Sampling
            {
                PlanStage stage;
                stage.stage_type = PlanStageType::SAMPLE;
                stage.kernel_id = KernelId::SAMPLE_GREEDY;
                stage.layer_idx = 0;
                stage.flags = 0;
                plan.stages.push_back(stage);
            }

            plan.num_stages = static_cast<uint32_t>(plan.stages.size());
            plans_.push_back(plan);
        }
    }

    std::string model_path_;
    bool loaded_ = false;
    ModelSpec spec_;
    std::vector<ShapeClass> shape_classes_;
    std::vector<ExecutionPlan> plans_;
    ModelWeights weights_;
};

// Register the adapter
REGISTER_ADAPTER("llama", LlamaAdapter);

// ============================================================================
// Adapter Registry Implementation
// ============================================================================

AdapterRegistry& AdapterRegistry::instance() {
    static AdapterRegistry registry;
    return registry;
}

void AdapterRegistry::register_adapter(const std::string& model_family, AdapterFactory factory) {
    adapters_[model_family] = std::move(factory);
}

std::unique_ptr<ModelAdapter> AdapterRegistry::create_adapter(const std::string& model_family) const {
    auto it = adapters_.find(model_family);
    if (it == adapters_.end()) {
        return nullptr;
    }
    return it->second();
}

std::vector<std::string> AdapterRegistry::list_adapters() const {
    std::vector<std::string> result;
    for (const auto& [family, _] : adapters_) {
        result.push_back(family);
    }
    return result;
}

} // namespace gpuabi
