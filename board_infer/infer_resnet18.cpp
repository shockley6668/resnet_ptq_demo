/**
 * ResNet18 featuremap .bin 板端推理 — hb_dnn (RDK X5)
 *
 * 输入格式 (input_type_rt=featuremap, NCHW, norm_type=no_preprocess):
 *   dtype  : float32
 *   layout : NCHW  (1, 3, 224, 224)
 *   值范围 : (pixel/255 - mean) / std，ImageNet mean/std
 *
 * 编译: 见 README 或 board_infer/CMakeLists.txt
 * 用法: ./infer_resnet18 resnet18_224x224_featuremap.bin coffee.jpg
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <dnn/hb_dnn.h>
#include <dnn/hb_sys.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

// ImageNet mean / std (RGB)
static const float MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float STD[3]  = {0.229f, 0.224f, 0.225f};

#define CHECK_DNN(call)                                                  \
    do {                                                                 \
        int _ret = (call);                                               \
        if (_ret != 0) {                                                 \
            std::cerr << "[DNN ERROR] " << #call << " returned " << _ret \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            std::exit(1);                                                \
        }                                                                \
    } while (0)

// ------------------------------------------------------------------ preprocess
// BGR imread -> RGB -> ShortSideResize(256) -> CenterCrop(224)
// -> float32 NCHW -> (x/255 - mean) / std
// ------------------------------------------------------------------ preprocess
static std::vector<float> preprocess(const std::string &img_path)
{
    cv::Mat bgr = cv::imread(img_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "Cannot read: " << img_path << "\n";
        std::exit(1);
    }

    // BGR -> RGB
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    // Short-side resize to 256
    int h = rgb.rows, w = rgb.cols;
    int nh, nw;
    if (h <= w) { nh = 256; nw = std::max(1, (int)std::round(w * 256.0 / h)); }
    else        { nw = 256; nh = std::max(1, (int)std::round(h * 256.0 / w)); }
    cv::resize(rgb, rgb, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);

    // Center crop 224x224
    int top  = (nh - 224) / 2;
    int left = (nw - 224) / 2;
    cv::Mat crop = rgb(cv::Rect(left, top, 224, 224)).clone();

    // HWC uint8 -> NCHW float32, normalize
    // dst layout: [C][H][W] = [3][224][224]
    std::vector<float> blob(3 * 224 * 224);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < 224; ++y) {
            for (int x = 0; x < 224; ++x) {
                float v = crop.at<cv::Vec3b>(y, x)[c] / 255.0f;
                blob[c * 224 * 224 + y * 224 + x] = (v - MEAN[c]) / STD[c];
            }
        }
    }
    return blob;
}

// ------------------------------------------------------------------ softmax
static std::vector<float> softmax(const float *logits, int n)
{
    float mx = *std::max_element(logits, logits + n);
    std::vector<float> prob(n);
    float sum = 0.f;
    for (int i = 0; i < n; ++i) { prob[i] = std::exp(logits[i] - mx); sum += prob[i]; }
    for (auto &p : prob) p /= sum;
    return prob;
}

// ------------------------------------------------------------------ load_classes
static std::vector<std::string> load_classes(const std::string &path)
{
    std::vector<std::string> cls;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) cls.push_back(line);
    return cls;
}

// ------------------------------------------------------------------ main
int main(int argc, char **argv)
{
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <model.bin> <image.jpg>\n";
        return 1;
    }
    const char *bin_path = argv[1];
    const std::string img_path = argv[2];
    const std::string cls_path = "imagenet_classes.txt";

    // ---- 1. Load model ----
    hbPackedDNNHandle_t packed_handle;
    const char *model_files[] = {bin_path};
    CHECK_DNN(hbDNNInitializeFromFiles(&packed_handle, model_files, 1));

    const char **model_name_list;
    int model_count = 0;
    CHECK_DNN(hbDNNGetModelNameList(&model_name_list, &model_count, packed_handle));
    const char *model_name = model_name_list[0];

    hbDNNHandle_t model_handle;
    CHECK_DNN(hbDNNGetModelHandle(&model_handle, packed_handle, model_name));
    std::cout << "model  : " << model_name << "\n";

    // ---- 2. Query input / output ----
    int input_count = 0, output_count = 0;
    CHECK_DNN(hbDNNGetInputCount(&input_count, model_handle));
    CHECK_DNN(hbDNNGetOutputCount(&output_count, model_handle));

    hbDNNTensorProperties input_props;
    CHECK_DNN(hbDNNGetInputTensorProperties(&input_props, model_handle, 0));
    auto &is = input_props.validShape;
    std::cout << "input  : shape=("
              << is.dimensionSize[0] << ","
              << is.dimensionSize[1] << ","
              << is.dimensionSize[2] << ","
              << is.dimensionSize[3] << ")  dtype=float32\n";

    hbDNNTensorProperties output_props;
    CHECK_DNN(hbDNNGetOutputTensorProperties(&output_props, model_handle, 0));

    // ---- 3. Preprocess ----
    std::vector<float> blob = preprocess(img_path);
    size_t input_bytes = blob.size() * sizeof(float);
    std::cout << "feed   : " << blob.size() << " floats  ("
              << input_bytes / 1024 << " KB)\n";

    // ---- 4. Allocate input tensor ----
    hbDNNTensor input_tensor;
    input_tensor.properties = input_props;
    CHECK_DNN(hbSysAllocCachedMem(&input_tensor.sysMem[0], input_bytes));
    std::memcpy(input_tensor.sysMem[0].virAddr, blob.data(), input_bytes);
    CHECK_DNN(hbSysFlushMem(&input_tensor.sysMem[0], HB_SYS_MEM_CACHE_CLEAN));

    // ---- 5. Allocate output tensor ----
    hbDNNTensor output_tensor;
    output_tensor.properties = output_props;
    int output_elem = 1;
    for (int d = 0; d < output_props.validShape.numDimensions; ++d)
        output_elem *= output_props.validShape.dimensionSize[d];
    size_t output_bytes = output_elem * sizeof(float);
    CHECK_DNN(hbSysAllocCachedMem(&output_tensor.sysMem[0], output_bytes));

    // ---- 6. Infer ----
    hbDNNTaskHandle_t task_handle = nullptr;
    hbDNNInferCtrlParam ctrl;
    ctrl.bpuCoreId = HB_BPU_CORE_ANY;
    ctrl.dspCoreId = HB_DSP_CORE_ANY;
    ctrl.priority  = 0;
    ctrl.more      = 0;
    ctrl.customId  = 0;
    ctrl.reserved1 = 0;
    ctrl.reserved2 = 0;

    hbDNNTensor *p_input  = &input_tensor;
    hbDNNTensor *p_output = &output_tensor;

    auto t0 = std::chrono::high_resolution_clock::now();
    CHECK_DNN(hbDNNInfer(&task_handle, &p_output, p_input, model_handle, &ctrl));
    CHECK_DNN(hbDNNWaitTaskDone(task_handle, 0));
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK_DNN(hbSysFlushMem(&output_tensor.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE));

    // ---- 7. Postprocess ----
    const float *logits = reinterpret_cast<float *>(output_tensor.sysMem[0].virAddr);
    std::vector<float> prob = softmax(logits, output_elem);

    std::vector<int> idx(output_elem);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int a, int b){ return prob[a] > prob[b]; });

    auto classes = load_classes(cls_path);

    std::cout << "\nlatency: " << ms << " ms\n";
    std::cout << "Top-5:\n";
    for (int r = 0; r < 5; ++r) {
        int i = idx[r];
        float p = prob[i] * 100.f;
        std::string name = (i < (int)classes.size()) ? classes[i] : std::to_string(i);
        int bar = (int)(p / 100.f * 40);
        std::printf("  #%d  [%4d] %-30s %5.2f%%  %s\n",
                    r + 1, i, name.c_str(), p, std::string(bar, '#').c_str());
    }

    // ---- 8. Cleanup ----
    hbDNNReleaseTask(task_handle);
    hbSysFreeMem(&input_tensor.sysMem[0]);
    hbSysFreeMem(&output_tensor.sysMem[0]);
    hbDNNRelease(packed_handle);
    return 0;
}
