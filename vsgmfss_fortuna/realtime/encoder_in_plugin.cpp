// TensorRT 10.14 IPluginV3 wrappers for GMFSS Phase B S4 (encoder1):
//   1. EncoderInstanceNormNHWC (v1): HWC8 FP16 I/O with strict FP32 shifted-sum +
//      Chan-Welford InstanceNorm2d + ReLU [+ Skip/Dual-IN Add + ReLU],
//      IPluginV3OneBuildV2 in-place aliasing (getAliasedInput(0) -> 0) for L2 residency,
//      and TRT-timed tactic selection across (G, G2) schedules.
//   2. EncoderNHWC3ToHWC8 (v1): [N, H, W, 3] FP16 LINEAR -> [N, outC, H, W] FP16 kHWC8.
//
// Exports TensorRT dynamic plugin library entry points (getCreators, setLoggerFinder)
// so trt.get_plugin_registry().load_library(dll_path) loads cleanly with ZERO link
// dependency on nvinfer_10.lib / nvinfer_10.dll.

#include "NvInferRuntime.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <cuda_runtime_api.h>

namespace gmfss_enc {
size_t workspace_bytes_impl(int32_t N, int32_t C, int32_t H, int32_t W, int32_t mode) noexcept;
cudaError_t launch_in_nhwc_impl(
    const void* input0,
    const void* input1,
    void* output,
    void* workspace,
    int32_t N, int32_t C, int32_t H, int32_t W,
    int32_t mode, float eps,
    int32_t tactic,
    cudaStream_t stream) noexcept;
cudaError_t launch_nhwc3_to_hwc8_impl(
    const void* input,
    void* output,
    int32_t N, int32_t H, int32_t W,
    cudaStream_t stream) noexcept;
void ensure_conv_smem_limits() noexcept;
size_t conv3x3_workspace_bytes_impl(int32_t N, int32_t Co, int32_t H, int32_t W, int32_t in_mode) noexcept;
cudaError_t launch_sm89_conv3x3_fused_impl(
    const void* input,
    const void* weight_packed,
    const void* skip,
    void* output,
    void* workspace,
    int32_t N, int32_t H_in, int32_t W_in, int32_t Ci,
    int32_t Co, int32_t stride,
    int32_t in_mode, float eps,
    int32_t tactic,
    cudaStream_t stream) noexcept;
}  // namespace gmfss_enc

namespace {

using namespace nvinfer1;

static ILoggerFinder* gLoggerFinder = nullptr;

static constexpr char const* kINPluginName = "EncoderInstanceNormNHWC";
static constexpr char const* kINPluginVersion = "1";
static constexpr char const* kPadPluginName = "EncoderNHWC3ToHWC8";
static constexpr char const* kPadPluginVersion = "1";
static constexpr char const* kConvPluginName = "EncoderSM89Conv3x3NHWC";
static constexpr char const* kConvPluginVersion = "1";
static constexpr char const* kPluginNamespace = "";

// ============================================================================
// Plugin 1: EncoderInstanceNormNHWC (IPluginV3OneBuildV2 with in-place aliasing)
// ============================================================================
class EncoderINPlugin final
    : public IPluginV3
    , public IPluginV3OneCore
    , public IPluginV3OneBuildV2
    , public IPluginV3OneRuntime
{
public:
    EncoderINPlugin(int32_t mode, float eps, int32_t inPlace = 1) noexcept
        : mMode(mode)
        , mEps(eps)
        , mInPlace(inPlace)
    {
        initSerializeFields();
    }

    EncoderINPlugin(EncoderINPlugin const& other) noexcept
        : mMode(other.mMode)
        , mEps(other.mEps)
        , mInPlace(other.mInPlace)
        , mTactic(other.mTactic)
    {
        initSerializeFields();
    }

    ~EncoderINPlugin() noexcept override = default;

    // --- IPluginV3 ---
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE:
            return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD:
            return static_cast<IPluginV3OneBuildV2*>(this);
        case PluginCapabilityType::kRUNTIME:
            return static_cast<IPluginV3OneRuntime*>(this);
        default:
            return nullptr;
        }
    }

    IPluginV3* clone() noexcept override {
        return new (std::nothrow) EncoderINPlugin(*this);
    }

    // --- IPluginV3OneCore ---
    AsciiChar const* getPluginName() const noexcept override { return kINPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kINPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    // --- IPluginV3OneBuildV2 ---
    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t getAliasedInput(int32_t outputIndex) noexcept override {
        // Safe elementwise in-place read-modify-write into input 0 after reduction completes.
        return (outputIndex == 0 && mInPlace != 0) ? 0 : -1;
    }

    int32_t getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs,
        DataType const* inputTypes, int32_t nbInputs) const noexcept override
    {
        const int32_t expectedIn = (mMode == 0) ? 1 : 2;
        if (nbInputs != expectedIn || nbOutputs != 1 || outputTypes == nullptr || inputTypes == nullptr) {
            return 1;
        }
        outputTypes[0] = inputTypes[0];
        return 0;
    }

    int32_t getOutputShapes(
        DimsExprs const* inputs, int32_t nbInputs,
        DimsExprs const* /*shapeInputs*/, int32_t /*nbShapeInputs*/,
        DimsExprs* outputs, int32_t nbOutputs,
        IExprBuilder& /*exprBuilder*/) noexcept override
    {
        const int32_t expectedIn = (mMode == 0) ? 1 : 2;
        if (nbInputs != expectedIn || nbOutputs != 1 || inputs == nullptr || outputs == nullptr) {
            return 1;
        }
        outputs[0] = inputs[0];
        return 0;
    }

    bool supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        const int32_t expectedIn = (mMode == 0) ? 1 : 2;
        if (nbInputs != expectedIn || nbOutputs != 1 || inOut == nullptr) return false;
        if (pos < 0 || pos >= nbInputs + nbOutputs) return false;

        auto const& desc = inOut[pos].desc;
        if (desc.type != DataType::kHALF) return false;
        if (desc.format != TensorFormat::kHWC8) return false;
        if (desc.dims.nbDims != 4) return false;
        if (desc.dims.d[1] > 0 && (desc.dims.d[1] % 8) != 0) return false;
        return true;
    }

    int32_t configurePlugin(
        DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        const int32_t expectedIn = (mMode == 0) ? 1 : 2;
        if (nbInputs != expectedIn || nbOutputs != 1 || in == nullptr || out == nullptr) {
            return 1;
        }
        return 0;
    }

    size_t getWorkspaceSize(
        DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        DynamicPluginTensorDesc const* /*outputs*/, int32_t /*nbOutputs*/) const noexcept override
    {
        if (inputs == nullptr || nbInputs < 1) return 0;
        Dims const& d = inputs[0].max;
        if (d.nbDims != 4) return 0;
        return gmfss_enc::workspace_bytes_impl(
            static_cast<int32_t>(d.d[0]),
            static_cast<int32_t>(d.d[1]),
            static_cast<int32_t>(d.d[2]),
            static_cast<int32_t>(d.d[3]),
            mMode);
    }

    int32_t getNbTactics() noexcept override { return 3; }

    int32_t getValidTactics(int32_t* tactics, int32_t nbTactics) noexcept override {
        if (tactics == nullptr || nbTactics < 3) return 1;
        tactics[0] = 1;  // G=60,  G2=120
        tactics[1] = 2;  // G=60,  G2=240
        tactics[2] = 3;  // G=120, G2=240
        return 0;
    }

    char const* getTimingCacheID() noexcept override {
        if (mInPlace != 0) {
            switch (mMode) {
            case 0: return "enc_in_nhwc_v3_ip_m0";
            case 1: return "enc_in_nhwc_v3_ip_m1";
            case 2: return "enc_in_nhwc_v3_ip_m2";
            default: return "enc_in_nhwc_v3_ip_mx";
            }
        }
        switch (mMode) {
        case 0: return "enc_in_nhwc_v3_oop_m0";
        case 1: return "enc_in_nhwc_v3_oop_m1";
        case 2: return "enc_in_nhwc_v3_oop_m2";
        default: return "enc_in_nhwc_v3_oop_mx";
        }
    }

    char const* getMetadataString() noexcept override {
        switch (mMode) {
        case 0: return "EncoderInstanceNormNHWC_V3(IN_RELU,FP32_SHIFTED_CHAN)";
        case 1: return "EncoderInstanceNormNHWC_V3(IN_RELU_ADD_RELU,FP32_SHIFTED_CHAN)";
        case 2: return "EncoderInstanceNormNHWC_V3(DUAL_IN_RELU_ADD_RELU,FP32_SHIFTED_CHAN)";
        default: return "EncoderInstanceNormNHWC_V3";
        }
    }

    // --- IPluginV3OneRuntime ---
    int32_t setTactic(int32_t tactic) noexcept override {
        mTactic = tactic;
        return 0;
    }

    int32_t onShapeChange(
        PluginTensorDesc const* in, int32_t nbInputs,
        PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        const int32_t expectedIn = (mMode == 0) ? 1 : 2;
        if (nbInputs != expectedIn || nbOutputs != 1 || in == nullptr || out == nullptr) {
            return 1;
        }
        return 0;
    }

    int32_t enqueue(
        PluginTensorDesc const* inputDesc, PluginTensorDesc const* /*outputDesc*/,
        void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override
    {
        if (inputDesc == nullptr || inputs == nullptr || outputs == nullptr) return 1;
        Dims const& d = inputDesc[0].dims;
        if (d.nbDims != 4) return 1;
        void const* in1 = (mMode > 0) ? inputs[1] : nullptr;
        cudaError_t err = gmfss_enc::launch_in_nhwc_impl(
            inputs[0], in1, outputs[0], workspace,
            static_cast<int32_t>(d.d[0]),
            static_cast<int32_t>(d.d[1]),
            static_cast<int32_t>(d.d[2]),
            static_cast<int32_t>(d.d[3]),
            mMode, mEps, mTactic, stream);
        return (err == cudaSuccess) ? 0 : 1;
    }

    IPluginV3* attachToContext(IPluginResourceContext* /*context*/) noexcept override {
        gmfss_enc::ensure_conv_smem_limits();
        return clone();
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        return &mFieldCollection;
    }

private:
    void initSerializeFields() noexcept {
        mFields[0] = PluginField{"mode", &mMode, PluginFieldType::kINT32, 1};
        mFields[1] = PluginField{"eps", &mEps, PluginFieldType::kFLOAT32, 1};
        mFields[2] = PluginField{"in_place", &mInPlace, PluginFieldType::kINT32, 1};
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }

    int32_t mMode{0};
    float mEps{1e-5f};
    int32_t mInPlace{1};
    int32_t mTactic{0};
    std::array<PluginField, 3> mFields{};
    PluginFieldCollection mFieldCollection{};
};

class EncoderINPluginCreator final : public IPluginCreatorV3One {
public:
    EncoderINPluginCreator() noexcept {
        mFieldAttrs[0] = PluginField{"mode", nullptr, PluginFieldType::kINT32, 1};
        mFieldAttrs[1] = PluginField{"eps", nullptr, PluginFieldType::kFLOAT32, 1};
        mFieldAttrs[2] = PluginField{"in_place", nullptr, PluginFieldType::kINT32, 1};
        mFC.nbFields = static_cast<int32_t>(mFieldAttrs.size());
        mFC.fields = mFieldAttrs.data();
    }

    AsciiChar const* getPluginName() const noexcept override { return kINPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kINPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFC; }

    IPluginV3* createPlugin(
        AsciiChar const* /*name*/, PluginFieldCollection const* fc, TensorRTPhase /*phase*/) noexcept override
    {
        int32_t mode = 0;
        float eps = 1e-5f;
        int32_t inPlace = 1;
        if (fc != nullptr && fc->fields != nullptr) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                auto const& f = fc->fields[i];
                if (f.name == nullptr || f.data == nullptr || f.length < 1) continue;
                if (std::strcmp(f.name, "mode") == 0 && f.type == PluginFieldType::kINT32) {
                    std::memcpy(&mode, f.data, sizeof(int32_t));
                } else if (std::strcmp(f.name, "eps") == 0 && f.type == PluginFieldType::kFLOAT32) {
                    std::memcpy(&eps, f.data, sizeof(float));
                } else if (std::strcmp(f.name, "in_place") == 0 && f.type == PluginFieldType::kINT32) {
                    std::memcpy(&inPlace, f.data, sizeof(int32_t));
                }
            }
        }
        if (mode < 0 || mode > 2) return nullptr;
        return new (std::nothrow) EncoderINPlugin(mode, eps, inPlace);
    }

private:
    std::array<PluginField, 3> mFieldAttrs{};
    PluginFieldCollection mFC{};
};

// ============================================================================
// Plugin 2: EncoderNHWC3ToHWC8 ([N, H, W, 3] FP16 LINEAR -> [N, outC, H, W] FP16 kHWC8)
// ============================================================================
class EncoderNHWC3ToHWC8Plugin final
    : public IPluginV3
    , public IPluginV3OneCore
    , public IPluginV3OneBuildV2
    , public IPluginV3OneRuntime
{
public:
    explicit EncoderNHWC3ToHWC8Plugin(int32_t outChannels = 8) noexcept
        : mOutChannels(outChannels)
    {
        initFields();
    }

    EncoderNHWC3ToHWC8Plugin(EncoderNHWC3ToHWC8Plugin const& other) noexcept
        : mOutChannels(other.mOutChannels)
    {
        initFields();
    }

    ~EncoderNHWC3ToHWC8Plugin() noexcept override = default;

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE:
            return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD:
            return static_cast<IPluginV3OneBuildV2*>(this);
        case PluginCapabilityType::kRUNTIME:
            return static_cast<IPluginV3OneRuntime*>(this);
        default:
            return nullptr;
        }
    }

    IPluginV3* clone() noexcept override {
        return new (std::nothrow) EncoderNHWC3ToHWC8Plugin(*this);
    }

    AsciiChar const* getPluginName() const noexcept override { return kPadPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPadPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getAliasedInput(int32_t /*outputIndex*/) noexcept override { return -1; }

    int32_t getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs,
        DataType const* inputTypes, int32_t nbInputs) const noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1 || outputTypes == nullptr || inputTypes == nullptr) return 1;
        outputTypes[0] = inputTypes[0];
        return 0;
    }

    int32_t getOutputShapes(
        DimsExprs const* inputs, int32_t nbInputs,
        DimsExprs const* /*shapeInputs*/, int32_t /*nbShapeInputs*/,
        DimsExprs* outputs, int32_t nbOutputs,
        IExprBuilder& exprBuilder) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1 || inputs == nullptr || outputs == nullptr) return 1;
        if (inputs[0].nbDims != 4) return 1;
        outputs[0].nbDims = 4;
        outputs[0].d[0] = inputs[0].d[0];
        outputs[0].d[1] = exprBuilder.constant(mOutChannels);
        outputs[0].d[2] = inputs[0].d[1];
        outputs[0].d[3] = inputs[0].d[2];
        return 0;
    }

    bool supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1 || inOut == nullptr) return false;
        if (pos < 0 || pos >= 2) return false;
        auto const& desc = inOut[pos].desc;
        if (desc.type != DataType::kHALF) return false;
        if (desc.dims.nbDims != 4) return false;
        if (pos == 0) {
            return desc.format == TensorFormat::kLINEAR && (desc.dims.d[3] == 3 || desc.dims.d[3] < 0);
        }
        return desc.format == TensorFormat::kHWC8 && (desc.dims.d[1] == mOutChannels || desc.dims.d[1] < 0);
    }

    int32_t configurePlugin(
        DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        return (nbInputs == 1 && nbOutputs == 1 && in != nullptr && out != nullptr) ? 0 : 1;
    }

    char const* getTimingCacheID() noexcept override {
        return (mOutChannels == 8) ? "enc_nhwc3_to_hwc8_c8_v1" : "enc_nhwc3_to_hwc8_c3_v1";
    }
    char const* getMetadataString() noexcept override { return "EncoderNHWC3ToHWC8(FP16)"; }

    int32_t onShapeChange(
        PluginTensorDesc const* in, int32_t nbInputs,
        PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        return (nbInputs == 1 && nbOutputs == 1 && in != nullptr && out != nullptr) ? 0 : 1;
    }

    int32_t enqueue(
        PluginTensorDesc const* inputDesc, PluginTensorDesc const* /*outputDesc*/,
        void const* const* inputs, void* const* outputs,
        void* /*workspace*/, cudaStream_t stream) noexcept override
    {
        if (inputDesc == nullptr || inputs == nullptr || outputs == nullptr) return 1;
        Dims const& d = inputDesc[0].dims;
        if (d.nbDims != 4 || d.d[3] != 3) return 1;
        cudaError_t err = gmfss_enc::launch_nhwc3_to_hwc8_impl(
            inputs[0], outputs[0],
            static_cast<int32_t>(d.d[0]),
            static_cast<int32_t>(d.d[1]),
            static_cast<int32_t>(d.d[2]),
            stream);
        return (err == cudaSuccess) ? 0 : 1;
    }

    IPluginV3* attachToContext(IPluginResourceContext* /*context*/) noexcept override {
        gmfss_enc::ensure_conv_smem_limits();
        return clone();
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        return &mFieldCollection;
    }

private:
    void initFields() noexcept {
        mField = PluginField{"out_channels", &mOutChannels, PluginFieldType::kINT32, 1};
        mFieldCollection.nbFields = 1;
        mFieldCollection.fields = &mField;
    }

    int32_t mOutChannels{8};
    PluginField mField{};
    PluginFieldCollection mFieldCollection{};
};

class EncoderNHWC3ToHWC8PluginCreator final : public IPluginCreatorV3One {
public:
    EncoderNHWC3ToHWC8PluginCreator() noexcept {
        mFieldAttr = PluginField{"out_channels", nullptr, PluginFieldType::kINT32, 1};
        mFC.nbFields = 1;
        mFC.fields = &mFieldAttr;
    }

    AsciiChar const* getPluginName() const noexcept override { return kPadPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPadPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFC; }

    IPluginV3* createPlugin(
        AsciiChar const* /*name*/, PluginFieldCollection const* fc, TensorRTPhase /*phase*/) noexcept override
    {
        int32_t outC = 8;
        if (fc != nullptr && fc->fields != nullptr) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                auto const& f = fc->fields[i];
                if (f.name != nullptr && f.data != nullptr && f.length >= 1 &&
                    std::strcmp(f.name, "out_channels") == 0 && f.type == PluginFieldType::kINT32) {
                    std::memcpy(&outC, f.data, sizeof(int32_t));
                }
            }
        }
        if (outC != 3 && outC != 8) return nullptr;
        return new (std::nothrow) EncoderNHWC3ToHWC8Plugin(outC);
    }

private:
    PluginField mFieldAttr{};
    PluginFieldCollection mFC{};
};

// ============================================================================
// Plugin 3: EncoderSM89Conv3x3NHWC (V7: 2D-Halo SM89 FP32-acc 3x3 Conv +
// Optional Fused Epilogue FP64-stats InstanceNorm2d + ReLU [+ SkipAdd + ReLU]!)
// Input 0: X [N, Ci, H, W] FP16 kHWC8
// Input 1: W_packed_halo [(Ci/32)*9, Co, 32] FP16 kLINEAR (TRT Constant)
// Input 2 (only when in_mode == 1): skip [N, Co, H, W] FP16 kHWC8
// Output 0: Y [N, Co, H, W] FP16 kHWC8
// ============================================================================
class EncoderSM89Conv3x3Plugin final
    : public IPluginV3
    , public IPluginV3OneCore
    , public IPluginV3OneBuildV2
    , public IPluginV3OneRuntime
{
public:
    EncoderSM89Conv3x3Plugin(int32_t co, int32_t stride, int32_t inMode = -1, float eps = 1e-5f) noexcept
        : mCo(co)
        , mStride(stride)
        , mInMode(inMode)
        , mEps(eps)
        , mTactic(1)
    {
        initFields();
    }

    EncoderSM89Conv3x3Plugin(EncoderSM89Conv3x3Plugin const& other) noexcept
        : mCo(other.mCo)
        , mStride(other.mStride)
        , mInMode(other.mInMode)
        , mEps(other.mEps)
        , mTactic(other.mTactic)
    {
        initFields();
    }

    ~EncoderSM89Conv3x3Plugin() noexcept override = default;

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuildV2*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        default: return nullptr;
        }
    }

    IPluginV3* clone() noexcept override {
        return new (std::nothrow) EncoderSM89Conv3x3Plugin(*this);
    }

    AsciiChar const* getPluginName() const noexcept override { return kConvPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kConvPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getAliasedInput(int32_t /*outputIndex*/) noexcept override { return -1; }

    int32_t expectedInputs() const noexcept { return (mInMode == 1) ? 3 : 2; }

    int32_t getOutputDataTypes(
        DataType* outputTypes, int32_t nbOutputs,
        DataType const* inputTypes, int32_t nbInputs) const noexcept override
    {
        if (nbInputs != expectedInputs() || nbOutputs != 1 || outputTypes == nullptr || inputTypes == nullptr) return 1;
        outputTypes[0] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(
        DimsExprs const* inputs, int32_t nbInputs,
        DimsExprs const* /*shapeInputs*/, int32_t /*nbShapeInputs*/,
        DimsExprs* outputs, int32_t nbOutputs,
        IExprBuilder& exprBuilder) noexcept override
    {
        if (nbInputs != expectedInputs() || nbOutputs != 1 || inputs == nullptr || outputs == nullptr) return 1;
        if (inputs[0].nbDims != 4) return 1;
        outputs[0].nbDims = 4;
        outputs[0].d[0] = inputs[0].d[0];
        outputs[0].d[1] = exprBuilder.constant(mCo);
        outputs[0].d[2] = inputs[0].d[2];
        outputs[0].d[3] = inputs[0].d[3];
        return 0;
    }

    bool supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != expectedInputs() || nbOutputs != 1 || inOut == nullptr) return false;
        if (pos < 0 || pos >= nbInputs + nbOutputs) return false;
        auto const& desc = inOut[pos].desc;
        if (desc.type != DataType::kHALF) return false;
        if (pos == 1) {
            if (desc.format != TensorFormat::kLINEAR || desc.dims.nbDims != 3) return false;
            if (desc.dims.d[1] != mCo || desc.dims.d[2] != 32 ||
                desc.dims.d[0] <= 0 || (desc.dims.d[0] % 9) != 0) {
                return false;
            }
            if (inOut[0].desc.dims.nbDims == 4 && inOut[0].desc.dims.d[1] > 0) {
                int64_t ci = inOut[0].desc.dims.d[1];
                if ((ci % 32) != 0 || desc.dims.d[0] != (ci / 32) * 9) return false;
            }
            return true;
        }
        if (desc.format != TensorFormat::kHWC8 || desc.dims.nbDims != 4) return false;
        if (pos == 0) {
            return desc.dims.d[1] > 0 && (desc.dims.d[1] % 32) == 0;
        }
        if (pos == 2 && mInMode == 1) {
            auto const& x = inOut[0].desc.dims;
            if (x.nbDims == 4 && x.d[0] > 0 && x.d[2] > 0 && x.d[3] > 0) {
                return desc.dims.d[0] == x.d[0] && desc.dims.d[1] == mCo &&
                       desc.dims.d[2] == x.d[2] && desc.dims.d[3] == x.d[3];
            }
            return desc.dims.d[1] == mCo;
        }
        return desc.dims.d[1] == mCo;
    }

    int32_t configurePlugin(
        DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        return (nbInputs == expectedInputs() && nbOutputs == 1 && in != nullptr && out != nullptr) ? 0 : 1;
    }

    size_t getWorkspaceSize(
        DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        DynamicPluginTensorDesc const* /*outputs*/, int32_t /*nbOutputs*/) const noexcept override
    {
        if (mInMode < 0 || inputs == nullptr || nbInputs < 1) return 0;
        Dims const& d = inputs[0].max;
        if (d.nbDims != 4) return 0;
        return gmfss_enc::conv3x3_workspace_bytes_impl(
            static_cast<int32_t>(d.d[0]), mCo,
            static_cast<int32_t>(d.d[2]), static_cast<int32_t>(d.d[3]),
            mInMode);
    }

    int32_t getNbTactics() noexcept override {
        return (mCo == 128) ? 3 : 2;
    }

    int32_t getValidTactics(int32_t* tactics, int32_t nbTactics) noexcept override {
        if (tactics == nullptr || nbTactics < getNbTactics()) return 1;
        tactics[0] = 1;  // TH=8, BN=Co
        tactics[1] = 2;  // TH=4, BN=Co
        if (mCo == 128) tactics[2] = 3;  // TH=8, BN=64
        return 0;
    }

    char const* getTimingCacheID() noexcept override {
        if (mInMode == 0) {
            if (mCo == 64) return "enc_sm89_v8_c3x3_in0_co64";
            if (mCo == 96) return "enc_sm89_v8_c3x3_in0_co96";
            return "enc_sm89_v8_c3x3_in0_co128";
        }
        if (mInMode == 1) {
            if (mCo == 64) return "enc_sm89_v8_c3x3_in1_co64";
            if (mCo == 96) return "enc_sm89_v8_c3x3_in1_co96";
            return "enc_sm89_v8_c3x3_in1_co128";
        }
        if (mCo == 64) return "enc_sm89_v8_c3x3_co64";
        if (mCo == 96) return "enc_sm89_v8_c3x3_co96";
        return "enc_sm89_v8_c3x3_co128";
    }

    char const* getMetadataString() noexcept override {
        if (mInMode == 0) return "EncoderSM89Conv3x3NHWC_V8_Halo(FP32acc+FusedFP32ShiftedIN_ReLU)";
        if (mInMode == 1) return "EncoderSM89Conv3x3NHWC_V8_Halo(FP32acc+FusedFP32ShiftedIN_Add_ReLU)";
        return "EncoderSM89Conv3x3NHWC_V8_Halo(FP32acc)";
    }

    int32_t setTactic(int32_t tactic) noexcept override {
        mTactic = tactic;
        return 0;
    }

    int32_t onShapeChange(
        PluginTensorDesc const* in, int32_t nbInputs,
        PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != expectedInputs() || nbOutputs != 1 || in == nullptr || out == nullptr) {
            return 1;
        }
        Dims const& xd = in[0].dims;
        Dims const& wd = in[1].dims;
        Dims const& yd = out[0].dims;
        if (xd.nbDims != 4 || wd.nbDims != 3 || yd.nbDims != 4) return 1;
        if (xd.d[0] <= 0 || xd.d[1] <= 0 || (xd.d[1] % 32) != 0 || xd.d[2] <= 0 || xd.d[3] <= 0) return 1;
        if (wd.d[0] != (xd.d[1] / 32) * 9 || wd.d[1] != mCo || wd.d[2] != 32) return 1;
        if (yd.d[0] != xd.d[0] || yd.d[1] != mCo || yd.d[2] != xd.d[2] || yd.d[3] != xd.d[3]) return 1;
        if (mInMode == 1) {
            Dims const& sd = in[2].dims;
            if (sd.nbDims != 4 || sd.d[0] != yd.d[0] || sd.d[1] != yd.d[1] ||
                sd.d[2] != yd.d[2] || sd.d[3] != yd.d[3]) {
                return 1;
            }
        }
        return 0;
    }

    int32_t enqueue(
        PluginTensorDesc const* inputDesc, PluginTensorDesc const* /*outputDesc*/,
        void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override
    {
        if (inputDesc == nullptr || inputs == nullptr || outputs == nullptr) return 1;
        Dims const& d = inputDesc[0].dims;
        if (d.nbDims != 4) return 1;
        void const* skipPtr = (mInMode == 1) ? inputs[2] : nullptr;
        cudaError_t err = gmfss_enc::launch_sm89_conv3x3_fused_impl(
            inputs[0], inputs[1], skipPtr, outputs[0], workspace,
            static_cast<int32_t>(d.d[0]),
            static_cast<int32_t>(d.d[2]),
            static_cast<int32_t>(d.d[3]),
            static_cast<int32_t>(d.d[1]),
            mCo, mStride, mInMode, mEps, mTactic, stream);
        return (err == cudaSuccess) ? 0 : 1;
    }

    IPluginV3* attachToContext(IPluginResourceContext* /*context*/) noexcept override {
        gmfss_enc::ensure_conv_smem_limits();
        return clone();
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        return &mFieldCollection;
    }

private:
    void initFields() noexcept {
        mFields[0] = PluginField{"co", &mCo, PluginFieldType::kINT32, 1};
        mFields[1] = PluginField{"stride", &mStride, PluginFieldType::kINT32, 1};
        mFields[2] = PluginField{"in_mode", &mInMode, PluginFieldType::kINT32, 1};
        mFields[3] = PluginField{"eps", &mEps, PluginFieldType::kFLOAT32, 1};
        mFieldCollection.nbFields = static_cast<int32_t>(mFields.size());
        mFieldCollection.fields = mFields.data();
    }

    int32_t mCo{64};
    int32_t mStride{1};
    int32_t mInMode{-1};
    float mEps{1e-5f};
    int32_t mTactic{1};
    std::array<PluginField, 4> mFields{};
    PluginFieldCollection mFieldCollection{};
};

class EncoderSM89Conv3x3PluginCreator final : public IPluginCreatorV3One {
public:
    EncoderSM89Conv3x3PluginCreator() noexcept {
        mFieldAttrs[0] = PluginField{"co", nullptr, PluginFieldType::kINT32, 1};
        mFieldAttrs[1] = PluginField{"stride", nullptr, PluginFieldType::kINT32, 1};
        mFieldAttrs[2] = PluginField{"in_mode", nullptr, PluginFieldType::kINT32, 1};
        mFieldAttrs[3] = PluginField{"eps", nullptr, PluginFieldType::kFLOAT32, 1};
        mFC.nbFields = static_cast<int32_t>(mFieldAttrs.size());
        mFC.fields = mFieldAttrs.data();
    }

    AsciiChar const* getPluginName() const noexcept override { return kConvPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kConvPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFC; }

    IPluginV3* createPlugin(
        AsciiChar const* /*name*/, PluginFieldCollection const* fc, TensorRTPhase /*phase*/) noexcept override
    {
        int32_t co = 64, stride = 1, inMode = -1;
        float eps = 1e-5f;
        if (fc != nullptr && fc->fields != nullptr) {
            for (int32_t i = 0; i < fc->nbFields; ++i) {
                auto const& f = fc->fields[i];
                if (f.name == nullptr || f.data == nullptr || f.length < 1) continue;
                if (std::strcmp(f.name, "co") == 0 && f.type == PluginFieldType::kINT32) {
                    std::memcpy(&co, f.data, sizeof(int32_t));
                } else if (std::strcmp(f.name, "stride") == 0 && f.type == PluginFieldType::kINT32) {
                    std::memcpy(&stride, f.data, sizeof(int32_t));
                } else if (std::strcmp(f.name, "in_mode") == 0 && f.type == PluginFieldType::kINT32) {
                    std::memcpy(&inMode, f.data, sizeof(int32_t));
                } else if (std::strcmp(f.name, "eps") == 0 && f.type == PluginFieldType::kFLOAT32) {
                    std::memcpy(&eps, f.data, sizeof(float));
                }
            }
        }
        if ((co != 64 && co != 96 && co != 128) || stride != 1 || inMode < -1 || inMode > 1) {
            return nullptr;
        }
        return new (std::nothrow) EncoderSM89Conv3x3Plugin(co, stride, inMode, eps);
    }

private:
    std::array<PluginField, 4> mFieldAttrs{};
    PluginFieldCollection mFC{};
};

static EncoderINPluginCreator gINCreator;
static EncoderNHWC3ToHWC8PluginCreator gPadCreator;
static EncoderSM89Conv3x3PluginCreator gConvCreator;
static IPluginCreatorInterface* const gCreators[] = {&gINCreator, &gPadCreator, &gConvCreator};

}  // namespace

extern "C" {

__declspec(dllexport) void setLoggerFinder(nvinfer1::ILoggerFinder* finder) noexcept {
    gLoggerFinder = finder;
}

__declspec(dllexport) nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nbCreators) noexcept {
    nbCreators = static_cast<int32_t>(sizeof(gCreators) / sizeof(gCreators[0]));
    return gCreators;
}

}  // extern "C"
