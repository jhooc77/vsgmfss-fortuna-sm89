// TensorRT 10.14 IPluginV3 wrapper for S2 L2-Banded Fused GridNet Upsample + Joined 3x3 Conv + Skip.
// Exports getCreators / setLoggerFinder for zero-link IPluginRegistry::loadLibrary loading.

#include "NvInferRuntime.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

extern "C" {

int gridnet_up_init_attributes();
size_t gridnet_up_workspace_bytes(int c_out, int h_in, int w_in, int num_bands, int tile_mode);

int gridnet_up_launch_fused(
    const void* up_in,
    const void* res_in,
    const void* skip,
    const void* w_deconv_packed,
    const void* b_deconv,
    const void* w_joined_packed,
    const void* b_joined,
    void* workspace,
    void* out0,
    void* out1,
    int c_in,
    int c_out,
    int h_in,
    int w_in,
    int num_bands,
    int num_outputs,
    int has_in_leaky,
    int out0_has_leaky,
    float alpha_in,
    float alpha_up,
    float alpha_out0,
    float alpha_out1,
    int tile_mode,
    cudaStream_t stream
);

} // extern "C"

namespace {

using namespace nvinfer1;

static constexpr char const* kPLUGIN_NAME = "GridNetUpJoinedFused";
static constexpr char const* kPLUGIN_VERSION = "1";
static constexpr char const* kPLUGIN_NAMESPACE = "";

static ILoggerFinder* gLoggerFinder = nullptr;

static void logError(char const* msg) noexcept {
    if (gLoggerFinder) {
        if (ILogger* logger = gLoggerFinder->findLogger()) {
            logger->log(ILogger::Severity::kERROR, msg);
            return;
        }
    }
    std::fprintf(stderr, "[GridNetUpJoinedFused ERROR] %s\n", msg);
}

struct PluginParams {
    int32_t c_in = 0;
    int32_t c_out = 0;
    int32_t h_in = 0;
    int32_t w_in = 0;
    int32_t num_bands = 4;
    int32_t num_outputs = 1;
    int32_t has_in_leaky = 0;
    int32_t out0_has_leaky = 0;
    int32_t tile_mode = 0;
    float alpha_in = 0.0f;
    float alpha_up = 0.0f;
    float alpha_out0 = 0.0f;
    float alpha_out1 = 0.0f;
};

struct HostWeights {
    std::vector<uint16_t> w_deconv_packed; // FP16 raw bits
    std::vector<float> b_deconv;
    std::vector<uint16_t> w_joined_packed; // FP16 raw bits
    std::vector<float> b_joined;
};

struct DeviceWeights {
    void* w_deconv = nullptr;
    void* b_deconv = nullptr;
    void* w_joined = nullptr;
    void* b_joined = nullptr;

    ~DeviceWeights() {
        if (w_deconv) cudaFree(w_deconv);
        if (b_deconv) cudaFree(b_deconv);
        if (w_joined) cudaFree(w_joined);
        if (b_joined) cudaFree(b_joined);
    }
};

static std::shared_ptr<DeviceWeights> uploadWeights(HostWeights const& h) noexcept {
    auto d = std::make_shared<DeviceWeights>();
    size_t wd_bytes = h.w_deconv_packed.size() * sizeof(uint16_t);
    size_t bd_bytes = h.b_deconv.size() * sizeof(float);
    size_t wj_bytes = h.w_joined_packed.size() * sizeof(uint16_t);
    size_t bj_bytes = h.b_joined.size() * sizeof(float);

    if (cudaMalloc(&d->w_deconv, wd_bytes) != cudaSuccess ||
        cudaMalloc(&d->b_deconv, bd_bytes) != cudaSuccess ||
        cudaMalloc(&d->w_joined, wj_bytes) != cudaSuccess ||
        cudaMalloc(&d->b_joined, bj_bytes) != cudaSuccess) {
        logError("cudaMalloc failed for plugin weights");
        return nullptr;
    }
    if (cudaMemcpy(d->w_deconv, h.w_deconv_packed.data(), wd_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d->b_deconv, h.b_deconv.data(), bd_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d->w_joined, h.w_joined_packed.data(), wj_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d->b_joined, h.b_joined.data(), bj_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        logError("cudaMemcpy H2D failed for plugin weights");
        return nullptr;
    }
    return d;
}

class GridNetUpPlugin final
    : public IPluginV3
    , public IPluginV3OneCore
    , public IPluginV3OneBuild
    , public IPluginV3OneRuntime {
public:
    GridNetUpPlugin(
        PluginParams const& params,
        std::shared_ptr<HostWeights const> hostW,
        std::shared_ptr<DeviceWeights const> devW)
        : mParams(params)
        , mHostW(std::move(hostW))
        , mDevW(std::move(devW)) {
        initStringsAndSerializeFC();
    }

    GridNetUpPlugin(GridNetUpPlugin const& other)
        : mParams(other.mParams)
        , mHostW(other.mHostW)
        , mDevW(other.mDevW) {
        initStringsAndSerializeFC();
    }

    ~GridNetUpPlugin() noexcept override = default;

    // --- IPluginV3 ---
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        try {
            if (type == PluginCapabilityType::kCORE) {
                return static_cast<IPluginV3OneCore*>(this);
            }
            if (type == PluginCapabilityType::kBUILD) {
                return static_cast<IPluginV3OneBuild*>(this);
            }
            if (type == PluginCapabilityType::kRUNTIME) {
                return static_cast<IPluginV3OneRuntime*>(this);
            }
        } catch (...) {
            return nullptr;
        }
        return nullptr;
    }

    IPluginV3* clone() noexcept override {
        try {
            return new GridNetUpPlugin(*this);
        } catch (...) {
            return nullptr;
        }
    }

    // --- IPluginV3OneCore ---
    AsciiChar const* getPluginName() const noexcept override { return kPLUGIN_NAME; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPLUGIN_VERSION; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPLUGIN_NAMESPACE; }

    // --- IPluginV3OneBuild ---
    int32_t configurePlugin(
        DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        if (nbInputs != 3 || nbOutputs != mParams.num_outputs) {
            return -1;
        }
        (void)in;
        (void)out;
        return 0;
    }

    int32_t getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs,
        DataType const* inputTypes, int32_t nbInputs) const noexcept override {
        if (nbInputs != 3 || nbOutputs != mParams.num_outputs) {
            return -1;
        }
        (void)inputTypes;
        for (int32_t i = 0; i < nbOutputs; ++i) {
            outputTypes[i] = DataType::kHALF;
        }
        return 0;
    }

    int32_t getOutputShapes(
        DimsExprs const* inputs, int32_t nbInputs,
        DimsExprs const* shapeInputs, int32_t nbShapeInputs,
        DimsExprs* outputs, int32_t nbOutputs,
        IExprBuilder& exprBuilder) noexcept override {
        if (nbInputs != 3 || nbOutputs != mParams.num_outputs) {
            return -1;
        }
        (void)shapeInputs;
        (void)nbShapeInputs;
        (void)exprBuilder;
        // inputs[1] is res_in with exact output dimensions [N, C_out, H_out, W_out].
        for (int32_t i = 0; i < nbOutputs; ++i) {
            outputs[i] = inputs[1];
        }
        return 0;
    }

    bool supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs, int32_t nbOutputs) noexcept override {
        if (nbInputs != 3 || nbOutputs != mParams.num_outputs) {
            return false;
        }
        if (pos < 0 || pos >= nbInputs + nbOutputs) {
            return false;
        }
        auto const& desc = inOut[pos].desc;
        if (desc.type != DataType::kHALF || desc.format != TensorFormat::kHWC8 || desc.dims.nbDims != 4) {
            return false;
        }
        if (pos == 0) {
            return desc.dims.d[0] == 1 && desc.dims.d[1] == mParams.c_in &&
                   desc.dims.d[2] == mParams.h_in && desc.dims.d[3] == mParams.w_in;
        }
        return desc.dims.d[0] == 1 && desc.dims.d[1] == mParams.c_out &&
               desc.dims.d[2] == mParams.h_in * 2 && desc.dims.d[3] == mParams.w_in * 2;
    }

    int32_t getNbOutputs() const noexcept override {
        return mParams.num_outputs;
    }

    size_t getWorkspaceSize(
        DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override {
        (void)inputs;
        (void)nbInputs;
        (void)outputs;
        (void)nbOutputs;
        return gridnet_up_workspace_bytes(
            mParams.c_out, mParams.h_in, mParams.w_in, mParams.num_bands, mParams.tile_mode);
    }

    char const* getTimingCacheID() noexcept override {
        return mCacheID.c_str();
    }

    char const* getMetadataString() noexcept override {
        return mCacheID.c_str();
    }

    // --- IPluginV3OneRuntime ---
    int32_t onShapeChange(
        PluginTensorDesc const* in, int32_t nbInputs,
        PluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        if (nbInputs != 3 || nbOutputs != mParams.num_outputs) {
            return -1;
        }
        if (in[0].dims.nbDims != 4 || in[1].dims.nbDims != 4 || in[2].dims.nbDims != 4) {
            return -2;
        }
        if (in[0].dims.d[0] != 1 || in[0].dims.d[1] != mParams.c_in ||
            in[0].dims.d[2] != mParams.h_in || in[0].dims.d[3] != mParams.w_in) {
            return -3;
        }
        if (in[1].dims.d[0] != 1 || in[1].dims.d[1] != mParams.c_out ||
            in[1].dims.d[2] != mParams.h_in * 2 || in[1].dims.d[3] != mParams.w_in * 2) {
            return -4;
        }
        if (in[2].dims.d[0] != 1 || in[2].dims.d[1] != mParams.c_out ||
            in[2].dims.d[2] != mParams.h_in * 2 || in[2].dims.d[3] != mParams.w_in * 2) {
            return -5;
        }
        for (int32_t i = 0; i < nbOutputs; ++i) {
            if (out[i].dims.nbDims != 4 || out[i].dims.d[0] != 1 ||
                out[i].dims.d[1] != mParams.c_out ||
                out[i].dims.d[2] != mParams.h_in * 2 || out[i].dims.d[3] != mParams.w_in * 2) {
                return -6;
            }
        }
        return 0;
    }

    int32_t enqueue(
        PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override {
        (void)inputDesc;
        (void)outputDesc;
        if (!mDevW || !workspace) {
            return -1;
        }
        return gridnet_up_launch_fused(
            inputs[0],
            inputs[1],
            inputs[2],
            mDevW->w_deconv,
            mDevW->b_deconv,
            mDevW->w_joined,
            mDevW->b_joined,
            workspace,
            outputs[0],
            (mParams.num_outputs == 2) ? outputs[1] : nullptr,
            mParams.c_in,
            mParams.c_out,
            mParams.h_in,
            mParams.w_in,
            mParams.num_bands,
            mParams.num_outputs,
            mParams.has_in_leaky,
            mParams.out0_has_leaky,
            mParams.alpha_in,
            mParams.alpha_up,
            mParams.alpha_out0,
            mParams.alpha_out1,
            mParams.tile_mode,
            stream
        );
    }

    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override {
        (void)context;
        return clone();
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        return &mSerializeFC;
    }

private:
    void initStringsAndSerializeFC() {
        char buf[192];
        std::snprintf(
            buf, sizeof(buf),
            "ci%d_co%d_h%d_w%d_b%d_no%d_il%d_ol%d_tm%d",
            mParams.c_in, mParams.c_out, mParams.h_in, mParams.w_in,
            mParams.num_bands, mParams.num_outputs,
            mParams.has_in_leaky, mParams.out0_has_leaky, mParams.tile_mode);
        mCacheID = buf;

        mSerializeFields.clear();
        mSerializeFields.emplace_back("c_in", &mParams.c_in, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("c_out", &mParams.c_out, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("h_in", &mParams.h_in, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("w_in", &mParams.w_in, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("num_bands", &mParams.num_bands, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("num_outputs", &mParams.num_outputs, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("has_in_leaky", &mParams.has_in_leaky, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("out0_has_leaky", &mParams.out0_has_leaky, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("tile_mode", &mParams.tile_mode, PluginFieldType::kINT32, 1);
        mSerializeFields.emplace_back("alpha_in", &mParams.alpha_in, PluginFieldType::kFLOAT32, 1);
        mSerializeFields.emplace_back("alpha_up", &mParams.alpha_up, PluginFieldType::kFLOAT32, 1);
        mSerializeFields.emplace_back("alpha_out0", &mParams.alpha_out0, PluginFieldType::kFLOAT32, 1);
        mSerializeFields.emplace_back("alpha_out1", &mParams.alpha_out1, PluginFieldType::kFLOAT32, 1);
        mSerializeFields.emplace_back(
            "w_deconv_packed", mHostW->w_deconv_packed.data(),
            PluginFieldType::kFLOAT16, static_cast<int32_t>(mHostW->w_deconv_packed.size()));
        mSerializeFields.emplace_back(
            "b_deconv", mHostW->b_deconv.data(),
            PluginFieldType::kFLOAT32, static_cast<int32_t>(mHostW->b_deconv.size()));
        mSerializeFields.emplace_back(
            "w_joined_packed", mHostW->w_joined_packed.data(),
            PluginFieldType::kFLOAT16, static_cast<int32_t>(mHostW->w_joined_packed.size()));
        mSerializeFields.emplace_back(
            "b_joined", mHostW->b_joined.data(),
            PluginFieldType::kFLOAT32, static_cast<int32_t>(mHostW->b_joined.size()));

        mSerializeFC.nbFields = static_cast<int32_t>(mSerializeFields.size());
        mSerializeFC.fields = mSerializeFields.data();
    }

    PluginParams mParams;
    std::shared_ptr<HostWeights const> mHostW;
    std::shared_ptr<DeviceWeights const> mDevW;
    std::string mCacheID;
    std::vector<PluginField> mSerializeFields;
    PluginFieldCollection mSerializeFC{};
};

class GridNetUpPluginCreator final : public IPluginCreatorV3One {
public:
    GridNetUpPluginCreator() {
        mFields.emplace_back("c_in", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("c_out", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("h_in", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("w_in", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("num_bands", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("num_outputs", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("has_in_leaky", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("out0_has_leaky", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("tile_mode", nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back("alpha_in", nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("alpha_up", nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("alpha_out0", nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("alpha_out1", nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back("w_deconv_packed", nullptr, PluginFieldType::kFLOAT16, 0);
        mFields.emplace_back("b_deconv", nullptr, PluginFieldType::kFLOAT32, 0);
        mFields.emplace_back("w_joined_packed", nullptr, PluginFieldType::kFLOAT16, 0);
        mFields.emplace_back("b_joined", nullptr, PluginFieldType::kFLOAT32, 0);
        mFC.nbFields = static_cast<int32_t>(mFields.size());
        mFC.fields = mFields.data();
    }

    AsciiChar const* getPluginName() const noexcept override { return kPLUGIN_NAME; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPLUGIN_VERSION; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPLUGIN_NAMESPACE; }

    PluginFieldCollection const* getFieldNames() noexcept override {
        return &mFC;
    }

    IPluginV3* createPlugin(
        AsciiChar const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override {
        (void)name;
        (void)phase;
        if (!fc || !fc->fields) {
            logError("Null PluginFieldCollection in createPlugin");
            return nullptr;
        }
        try {
            PluginParams p{};
            auto hw = std::make_shared<HostWeights>();

            for (int32_t i = 0; i < fc->nbFields; ++i) {
                PluginField const& f = fc->fields[i];
                if (!f.name || !f.data) continue;
                if (std::strcmp(f.name, "c_in") == 0) {
                    p.c_in = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "c_out") == 0) {
                    p.c_out = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "h_in") == 0) {
                    p.h_in = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "w_in") == 0) {
                    p.w_in = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "num_bands") == 0) {
                    p.num_bands = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "num_outputs") == 0) {
                    p.num_outputs = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "has_in_leaky") == 0) {
                    p.has_in_leaky = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "out0_has_leaky") == 0) {
                    p.out0_has_leaky = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "tile_mode") == 0) {
                    p.tile_mode = *static_cast<int32_t const*>(f.data);
                } else if (std::strcmp(f.name, "alpha_in") == 0) {
                    p.alpha_in = *static_cast<float const*>(f.data);
                } else if (std::strcmp(f.name, "alpha_up") == 0) {
                    p.alpha_up = *static_cast<float const*>(f.data);
                } else if (std::strcmp(f.name, "alpha_out0") == 0) {
                    p.alpha_out0 = *static_cast<float const*>(f.data);
                } else if (std::strcmp(f.name, "alpha_out1") == 0) {
                    p.alpha_out1 = *static_cast<float const*>(f.data);
                } else if (std::strcmp(f.name, "w_deconv_packed") == 0) {
                    auto const* ptr = static_cast<uint16_t const*>(f.data);
                    hw->w_deconv_packed.assign(ptr, ptr + f.length);
                } else if (std::strcmp(f.name, "b_deconv") == 0) {
                    auto const* ptr = static_cast<float const*>(f.data);
                    hw->b_deconv.assign(ptr, ptr + f.length);
                } else if (std::strcmp(f.name, "w_joined_packed") == 0) {
                    auto const* ptr = static_cast<uint16_t const*>(f.data);
                    hw->w_joined_packed.assign(ptr, ptr + f.length);
                } else if (std::strcmp(f.name, "b_joined") == 0) {
                    auto const* ptr = static_cast<float const*>(f.data);
                    hw->b_joined.assign(ptr, ptr + f.length);
                }
            }

            if (!((p.c_in == 192 && p.c_out == 128) || (p.c_in == 128 && p.c_out == 64))) {
                logError("Unsupported (c_in, c_out) configuration");
                return nullptr;
            }
            if (p.num_bands < 1 || (p.num_outputs != 1 && p.num_outputs != 2)) {
                logError("Invalid num_bands or num_outputs");
                return nullptr;
            }
            size_t expect_wd = static_cast<size_t>(4 * p.c_in) * static_cast<size_t>(4 * p.c_out);
            size_t expect_wj = static_cast<size_t>(18 * p.c_out) * static_cast<size_t>(p.c_out);
            if (hw->w_deconv_packed.size() != expect_wd ||
                hw->b_deconv.size() != static_cast<size_t>(p.c_out) ||
                hw->w_joined_packed.size() != expect_wj ||
                hw->b_joined.size() != static_cast<size_t>(p.c_out)) {
                logError("Weight/bias size mismatch in createPlugin");
                return nullptr;
            }
            if (p.has_in_leaky && (p.alpha_in < 0.0f || p.alpha_in > 1.0f)) {
                logError("Prologue alpha_in must be in [0, 1]");
                return nullptr;
            }

            if (gridnet_up_init_attributes() != 0) {
                logError("gridnet_up_init_attributes failed");
                return nullptr;
            }
            auto dw = uploadWeights(*hw);
            if (!dw) {
                return nullptr;
            }
            return new GridNetUpPlugin(p, std::move(hw), std::move(dw));
        } catch (...) {
            logError("Exception in GridNetUpPluginCreator::createPlugin");
            return nullptr;
        }
    }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mFC{};
};

} // namespace

#ifdef _WIN32
#define TRT_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TRT_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

TRT_PLUGIN_EXPORT nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nbCreators) {
    static GridNetUpPluginCreator creator;
    static nvinfer1::IPluginCreatorInterface* list[] = {&creator};
    nbCreators = 1;
    return list;
}

TRT_PLUGIN_EXPORT void setLoggerFinder(nvinfer1::ILoggerFinder* finder) {
    gLoggerFinder = finder;
}

} // extern "C"
