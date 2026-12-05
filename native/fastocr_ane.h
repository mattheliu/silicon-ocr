#ifndef FASTOCR_ANE_H
#define FASTOCR_ANE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FASTOCR_ABI_VERSION 3

#if defined(__GNUC__) || defined(__clang__)
#define FASTOCR_API __attribute__((visibility("default")))
#else
#define FASTOCR_API
#endif

typedef struct FastOcrEngine FastOcrEngine;

enum FastOcrMode {
    FASTOCR_MODE_CASCADE  = 0,  // tiny_rec (ANE/GPU) + low-conf -> small_rec (CPU MNN)
    FASTOCR_MODE_ACCURATE = 1,  // 100% small_rec (18,709 chars)
    FASTOCR_MODE_TINY     = 2,  // tiny_rec only (fastest)
};

enum FastOcrRecEngine {
    FASTOCR_REC_GPU  = 0,  // dedicated GPU for batch rec, ANE dedicated to det
    FASTOCR_REC_ANE  = 1,  // ANE for both det & rec
    FASTOCR_REC_BOTH = 2,  // ANE + GPU deterministic dual-lane rec
};

typedef struct {
    const char* coreml_dir;
    const char* tiny_rec_mnn;
    const char* small_rec_mnn;
    const char* dict1_path;
    const char* dict2_path;
    int mode;              // FastOcrMode (default 0 = CASCADE)
    int det_limit;         // max side length for det; <= 0 -> 1280. >1280 triggers tiling
    float det_thresh;      // < 0 or non-finite -> 0.3   (0 is a valid value since ABI v3)
    float box_thresh;      // < 0 or non-finite -> 0.6   (0 is a valid value since ABI v3)
    float unclip_ratio;    // < 0 or non-finite -> 1.5   (0 is a valid value since ABI v3)
    float cascade_thr;     // < 0 or non-finite -> 0.5   (0 disables the cascade second pass)
    int rec_engine;        // FastOcrRecEngine (default 0 = GPU)
    int decoders;          // <= 0 -> 4 decode threads (batch path; never more than the batch size)
    int cpu_workers;       // <= 0 -> auto: 2 (CASCADE/TINY) or 6 (ACCURATE without the CoreML small-rec
                           // models). ACCURATE with them uses 2 CPU workers whatever this value is:
                           // the CPU then only reads lines wider than the largest rec bucket.
    int decode_half;       // 1 = 1/2 DCT decode for JPEGs with max side > 2000 (boxes stay in full-res coords)
} FastOcrConfig;

typedef struct {
    float box[8];          // [x0,y0, x1,y1, x2,y2, x3,y3] clockwise: tl, tr, br, bl
    float score;           // mean char confidence [0, 1]
    const char* text;      // UTF-8 null-terminated string
} FastOcrLine;

typedef struct {
    FastOcrLine* lines;
    int count;
    double det_ms;
    double rec_ms;
    double total_ms;
    int status;            // 0 = OK, non-zero = error
    const char* error;     // UTF-8 error message if status != 0, else NULL
} FastOcrResult;

typedef struct {
    FastOcrResult* items;
    int count;
    double total_ms;
} FastOcrBatchResult;

FASTOCR_API int fastocr_abi_version(void);
// Fill `cfg` with the documented defaults (all paths NULL). Since ABI v3 a zero-initialised
// struct no longer means "all defaults" for the float thresholds; call this first instead.
FASTOCR_API void fastocr_config_init(FastOcrConfig* cfg);
FASTOCR_API const char* fastocr_last_error(void);

FASTOCR_API FastOcrEngine* fastocr_create(const FastOcrConfig* cfg);
// Waits for the call currently running on this engine to finish, then frees it. The caller must
// ensure no other call on `eng` is running, queued (blocked waiting for the engine) or started
// afterwards: those would touch freed memory. The Python wrapper serialises close() with calls.
FASTOCR_API void fastocr_destroy(FastOcrEngine* eng);

// Single-image calls return NULL on failure; read fastocr_last_error() on the same thread. A
// non-NULL result always has status 0. Batch calls instead report status/error per item.
// Images are limited to 32768 px per side and 100 MP. A JPEG that is truncated far below the
// size its header declares is rejected rather than padded (decompression-bomb guard).
// stride_bytes: 0 = tightly packed (w * 3); otherwise must be >= w * 3.
FASTOCR_API FastOcrResult* fastocr_run_bgr(FastOcrEngine* eng, const uint8_t* data, int w, int h, int stride_bytes, int is_rgb);
FASTOCR_API FastOcrResult* fastocr_run_bytes(FastOcrEngine* eng, const uint8_t* buf, size_t len);
FASTOCR_API FastOcrResult* fastocr_run_file(FastOcrEngine* eng, const char* path);

FASTOCR_API FastOcrResult* fastocr_run_bgr_opts(FastOcrEngine* eng, const uint8_t* data, int w, int h, int stride_bytes, int is_rgb, int use_det, int use_rec);
FASTOCR_API FastOcrResult* fastocr_run_bytes_opts(FastOcrEngine* eng, const uint8_t* buf, size_t len, int use_det, int use_rec);
FASTOCR_API FastOcrResult* fastocr_run_file_opts(FastOcrEngine* eng, const char* path, int use_det, int use_rec);

FASTOCR_API void fastocr_free_result(FastOcrResult* res);

FASTOCR_API FastOcrBatchResult* fastocr_run_files_batch(FastOcrEngine* eng, const char** paths, int n);
FASTOCR_API FastOcrBatchResult* fastocr_run_bgrs_batch(FastOcrEngine* eng,
                                                       const uint8_t** ptrs,
                                                       const int* ws,
                                                       const int* hs,
                                                       const int* strides,
                                                       const int* is_rgbs,
                                                       int n);
FASTOCR_API void fastocr_free_batch_result(FastOcrBatchResult* res);

#ifdef __cplusplus
}
#endif

#endif // FASTOCR_ANE_H
