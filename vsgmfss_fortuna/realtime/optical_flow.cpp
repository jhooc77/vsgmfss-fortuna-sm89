// NVIDIA Optical Flow SDK 2.x CUDA driver interface. All buffers stay on the GPU.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda.h>
#include "nvOpticalFlowCuda.h"
#include <cstdint>
#include <memory>

struct Buffer {
    NvOFGPUBufferHandle handle{};
    CUdeviceptr ptr{};
    size_t pitch{};
};

struct Session {
    HMODULE library{};
    NV_OF_CUDA_API_FUNCTION_LIST api{};
    NvOFHandle handle{};
    Buffer src[2], dest, hint;
    unsigned width{}, height{};
    ~Session() {
        if (handle) {
            for (auto *b : {&src[0], &src[1], &dest, &hint})
                if (b->handle) api.nvOFDestroyGPUBufferCuda(b->handle);
            api.nvOFDestroy(handle);
        }
        if (library) FreeLibrary(library);
    }

    int buffer(Buffer& b, unsigned w, unsigned h, NV_OF_BUFFER_USAGE usage, NV_OF_BUFFER_FORMAT format) {
        NV_OF_BUFFER_DESCRIPTOR desc{w,h,usage,format};
        auto status=api.nvOFCreateGPUBufferCuda(handle,&desc,NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR,&b.handle);
        if (status) return status;
        NV_OF_CUDA_BUFFER_STRIDE_INFO layout{};
        status=api.nvOFGPUBufferGetStrideInfo(b.handle,&layout);
        if (status) return status;
        b.pitch=layout.strideInfo[0].strideXInBytes;
        b.ptr=api.nvOFGPUBufferGetCUdeviceptr(b.handle);
        return b.ptr ? 0 : -4;
    }
};

static int copy_rows(CUdeviceptr src, size_t src_pitch, CUdeviceptr dst, size_t dst_pitch,
                     unsigned bytes, unsigned rows, CUstream stream) {
    CUDA_MEMCPY2D op{};
    op.srcMemoryType=op.dstMemoryType=CU_MEMORYTYPE_DEVICE;
    op.srcDevice=src; op.srcPitch=src_pitch;
    op.dstDevice=dst; op.dstPitch=dst_pitch;
    op.WidthInBytes=bytes; op.Height=rows;
    return cuMemcpy2DAsync(&op,stream);
}

extern "C" __declspec(dllexport) int create_flow(unsigned w,unsigned h,int hints,Session** out) {
    auto s=std::make_unique<Session>();
    s->width=w; s->height=h;
    CUcontext context{};
    if (cuCtxGetCurrent(&context)!=CUDA_SUCCESS || !context) return -1;
    s->library=LoadLibraryExW(L"nvofapi64.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!s->library) return -2;
    auto init=reinterpret_cast<decltype(&NvOFAPICreateInstanceCuda)>(GetProcAddress(s->library,"NvOFAPICreateInstanceCuda"));
    if (!init) return -3;
    int e=init(NV_OF_API_VERSION,&s->api);
    if (e) return e;
    if ((e=s->api.nvCreateOpticalFlowCuda(context,&s->handle))) return e;
    NV_OF_INIT_PARAMS cfg{};
    cfg.width=w; cfg.height=h; cfg.mode=NV_OF_MODE_OPTICALFLOW;
    cfg.perfLevel=NV_OF_PERF_LEVEL_MEDIUM; cfg.outGridSize=NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
    cfg.enableExternalHints=hints ? NV_OF_TRUE : NV_OF_FALSE;
    if (hints) cfg.hintGridSize=NV_OF_HINT_VECTOR_GRID_SIZE_4;
    if ((e=s->api.nvOFInit(s->handle,&cfg))) return e;
    for (auto& b:s->src)
        if ((e=s->buffer(b,w,h,NV_OF_BUFFER_USAGE_INPUT,NV_OF_BUFFER_FORMAT_GRAYSCALE8))) return e;
    if ((e=s->buffer(s->dest,w/4,h/4,NV_OF_BUFFER_USAGE_OUTPUT,NV_OF_BUFFER_FORMAT_SHORT2))) return e;
    if (hints && (e=s->buffer(s->hint,w/4,h/4,NV_OF_BUFFER_USAGE_HINT,NV_OF_BUFFER_FORMAT_SHORT2))) return e;
    *out=s.release();
    return 0;
}

extern "C" __declspec(dllexport) int compute_flow(Session* s,CUdeviceptr a,CUdeviceptr b,CUdeviceptr hints,
                                                  CUdeviceptr out,CUstream stream) {
    unsigned w=s->width, h=s->height;
    int e=s->api.nvOFSetIOCudaStreams(s->handle,stream,stream);
    if (e) return e;
    if ((e=copy_rows(a,w,s->src[0].ptr,s->src[0].pitch,w,h,stream))) return e;
    if ((e=copy_rows(b,w,s->src[1].ptr,s->src[1].pitch,w,h,stream))) return e;
    for (int d=0;d<2;++d) {
        size_t offset=size_t(d)*w*(h/4);
        NV_OF_EXECUTE_INPUT_PARAMS in{};
        in.inputFrame=s->src[d].handle;
        in.referenceFrame=s->src[1-d].handle;
        in.disableTemporalHints=NV_OF_TRUE;
        if (s->hint.handle) {
            if ((e=copy_rows(hints+offset,w,s->hint.ptr,s->hint.pitch,w,h/4,stream))) return e;
            in.externalHints=s->hint.handle;
        }
        NV_OF_EXECUTE_OUTPUT_PARAMS params{};
        params.outputBuffer=s->dest.handle;
        if ((e=s->api.nvOFExecute(s->handle,&in,&params))) return e;
        if ((e=copy_rows(s->dest.ptr,s->dest.pitch,out+offset,w,w,h/4,stream))) return e;
    }
    return 0;
}

extern "C" __declspec(dllexport) void close_flow(Session* s) { delete s; }
