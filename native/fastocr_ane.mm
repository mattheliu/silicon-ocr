// fastocr_ane.mm —— libfastocr_ane.dylib 核心实现（Apple Silicon ANE + GPU + CPU 三引擎异构 C ABI）
//
// 特性：
//   1. 支持内存零拷贝输入 (BGR/RGB numpy 指针)、编码字节流 (JPEG/PNG bytes)、文件路径
//   2. 6 个静态单形状 ANE 检测桶 (640x640, 640x960, 960x640, 1280x896, 896x1280, 1280x1280) + 长图自动切块与去重/合并
//   3. EXIF 8 种方向自动转正 + 透明背景 PNG 合成（按半透明边缘像素的亮度自动选黑/白底）
//   4. 确定性多车道调度 + 引擎级线程安全 + C ABI 异常安全与错误透传
//   5. ~/Library/Caches/silicon-ocr 内容哈希 .mlmodelc 缓存（原子重命名，支持只读模型目录）

#include "fastocr_ane.h"

#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <CommonCrypto/CommonDigest.h>

#include <turbojpeg.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <MNN/Interpreter.hpp>
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>

using namespace MNN;
using namespace MNN::Express;

namespace {

static constexpr int kMaxSide = 32768;
// 100 MP. A decoded image needs 3 bytes per pixel (plus a transient 4-byte RGBA buffer for
// non-JPEG formats), so this bounds one decode to well under 1 GB.
static constexpr int64_t kMaxPixels = 100000000LL;

thread_local std::string g_last_error;

static void clear_last_error() {
    g_last_error.clear();
}

static void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

static char* dup_cstr(const std::string& s) {
    char* p = new char[s.size() + 1];
    std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static bool validate_dims(int w, int h, std::string& err) {
    if (w <= 0 || h <= 0) {
        err = "Invalid image dimensions: " + std::to_string(w) + "x" + std::to_string(h);
        return false;
    }
    if (w > kMaxSide || h > kMaxSide) {
        err = "Image side length exceeds limit (" + std::to_string(kMaxSide) + "): " +
              std::to_string(w) + "x" + std::to_string(h);
        return false;
    }
    if ((int64_t)w * (int64_t)h > kMaxPixels) {
        err = "Image pixel count exceeds " + std::to_string(kMaxPixels / 1000000) + " MP limit: " +
              std::to_string(w) + "x" + std::to_string(h);
        return false;
    }
    return true;
}

// stride_bytes == 0 means tightly packed (w * 3). Anything else must cover a full BGR/RGB row,
// otherwise row reads run past the caller's buffer.
static bool validate_stride(int w, int stride_bytes, std::string& err) {
    if (stride_bytes == 0) return true;
    if (stride_bytes < 0 || (int64_t)stride_bytes < (int64_t)w * 3) {
        err = "Invalid row stride " + std::to_string(stride_bytes) + " for width " + std::to_string(w) +
              " (must be 0 or >= width * 3)";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ 图像视图（支持外部零拷贝或自有 buffer）
struct ImageView {
    int w = 0, h = 0;
    int stride = 0;       // bytes per row
    bool is_rgb = false;  // false = BGR (OpenCV/Paddle default), true = RGB (PIL)
    const uint8_t* ptr = nullptr;
    std::vector<uint8_t> owned;

    float coord_sx = 1.0f, coord_sy = 1.0f; // 原图坐标还原系数（decode_half 时 > 1）

    void allocate_bgr(int w_, int h_) {
        w = w_; h = h_; stride = w_ * 3; is_rgb = false;
        owned.resize((size_t)h_ * stride);
        ptr = owned.data();
    }
    void wrap_external(const uint8_t* p, int w_, int h_, int stride_, bool rgb) {
        w = w_; h = h_; stride = stride_ > 0 ? stride_ : w_ * 3; is_rgb = rgb;
        ptr = p;
    }
    ImageView subview(int x0, int y0, int sw, int sh) const {
        ImageView sv;
        sv.w = sw;
        sv.h = sh;
        sv.stride = stride;
        sv.is_rgb = is_rgb;
        sv.ptr = ptr + (size_t)y0 * stride + (size_t)x0 * 3;
        return sv;
    }
    inline const uint8_t* row(int y) const { return ptr + (size_t)y * stride; }
    inline const uint8_t* px(int x, int y) const { return ptr + (size_t)y * stride + (size_t)x * 3; }
};

struct TjHolder {
    tjhandle h = nullptr;
    TjHolder() { h = tjInitDecompress(); }
    ~TjHolder() { if (h) tjDestroy(h); }
};

// 仅读取 EXIF Orientation 元数据（不解码像素），返回 1..8
static int read_exif_orientation(const uint8_t* buf, size_t len) {
    @autoreleasepool {
        CFDataRef data = CFDataCreateWithBytesNoCopy(nullptr, buf, (CFIndex)len, kCFAllocatorNull);
        if (!data) return 1;
        CGImageSourceRef src = CGImageSourceCreateWithData(data, nullptr);
        CFRelease(data);
        if (!src) return 1;
        int orient = 1;
        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
        if (props) {
            CFTypeRef val = CFDictionaryGetValue(props, kCGImagePropertyOrientation);
            if (val && CFGetTypeID(val) == CFNumberGetTypeID()) {
                int v = 1;
                if (CFNumberGetValue((CFNumberRef)val, kCFNumberIntType, &v) && v >= 1 && v <= 8) {
                    orient = v;
                }
            }
            CFRelease(props);
        }
        CFRelease(src);
        return orient;
    }
}

// 按 EXIF Orientation (1..8) 对 BGR 图像就地转正
static void apply_exif_orientation(ImageView& img, int orient) {
    if (orient <= 1 || orient > 8 || img.w <= 0 || img.h <= 0) return;
    const int w = img.w, h = img.h;
    const int nw = (orient >= 5) ? h : w;
    const int nh = (orient >= 5) ? w : h;
    std::vector<uint8_t> dst((size_t)nw * nh * 3);
    for (int y = 0; y < h; y++) {
        const uint8_t* srow = img.row(y);
        for (int x = 0; x < w; x++) {
            int dx = x, dy = y;
            switch (orient) {
                case 2: dx = w - 1 - x; dy = y; break;
                case 3: dx = w - 1 - x; dy = h - 1 - y; break;
                case 4: dx = x;         dy = h - 1 - y; break;
                case 5: dx = y;         dy = x; break;
                case 6: dx = h - 1 - y; dy = x; break;
                case 7: dx = h - 1 - y; dy = w - 1 - x; break;
                case 8: dx = y;         dy = w - 1 - x; break;
                default: break;
            }
            const uint8_t* sp = srow + (size_t)x * 3;
            uint8_t* dp = dst.data() + ((size_t)dy * nw + dx) * 3;
            dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
        }
    }
    img.w = nw;
    img.h = nh;
    img.stride = nw * 3;
    if (orient >= 5) std::swap(img.coord_sx, img.coord_sy);
    img.owned = std::move(dst);
    img.ptr = img.owned.data();
}

static bool decode_imageio_bytes(const uint8_t* buf, size_t len, ImageView& out, std::string& err) {
    @autoreleasepool {
        CFDataRef data = CFDataCreateWithBytesNoCopy(nullptr, buf, (CFIndex)len, kCFAllocatorNull);
        if (!data) { err = "CFDataCreateWithBytesNoCopy failed"; return false; }
        CGImageSourceRef src = CGImageSourceCreateWithData(data, nullptr);
        CFRelease(data);
        if (!src) { err = "CGImageSourceCreateWithData failed"; return false; }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) { err = "Failed to decode image via ImageIO"; return false; }
        int w = (int)CGImageGetWidth(img), h = (int)CGImageGetHeight(img);
        if (!validate_dims(w, h, err)) { CGImageRelease(img); return false; }

        std::vector<uint8_t> rgba((size_t)w * h * 4, 0);
        CGColorSpaceRef cs = CGImageGetColorSpace(img);
        bool own = false;
        if (!cs || CGColorSpaceGetModel(cs) != kCGColorSpaceModelRGB) {
            cs = CGColorSpaceCreateDeviceRGB(); own = true;
        }
        // PremultipliedLast + Copy 保留真实 alpha，后续按前景亮度自动选黑/白底色合成（支持黑字透明底 & 白字透明底）
        CGBitmapInfo binfo = (CGBitmapInfo)kCGImageAlphaPremultipliedLast | kCGImageByteOrder32Big;
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, (size_t)w * 4, cs, binfo);
        if (!ctx) {
            if (!own) { cs = CGColorSpaceCreateDeviceRGB(); own = true; }
            ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, (size_t)w * 4, cs, binfo);
        }
        if (!ctx) {
            if (own) CGColorSpaceRelease(cs);
            CGImageRelease(img);
            err = "CGBitmapContextCreate failed";
            return false;
        }
        CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
        CGContextRelease(ctx);
        if (own) CGColorSpaceRelease(cs);
        CGImageRelease(img);

        const size_t n = (size_t)w * h;
        const uint8_t* s = rgba.data();
        bool has_alpha = false;
        for (size_t i = 0; i < n; i++) {
            if (s[i * 4 + 3] < 255) { has_alpha = true; break; }
        }
        int bg = 255;
        if (has_alpha) {
            // Pick the background from the colour of partially transparent pixels (the anti-aliased
            // edges of glyphs drawn over transparency): bright edges mean light text -> black
            // background, otherwise white. Large opaque areas (e.g. a white card) must not decide
            // it, or dark text on the transparent part vanishes. Without any partial pixels, fall
            // back to the mean colour of all non-transparent pixels.
            double edge_sum = 0.0, fg_sum = 0.0;
            size_t edge_cnt = 0, fg_cnt = 0;
            for (size_t i = 0; i < n; i++) {
                const uint8_t a = s[i * 4 + 3];
                if (a <= 16) continue;
                const double inv_a = 255.0 / (double)a;  // un-premultiply
                const double luma = (std::min(255.0, s[i * 4 + 0] * inv_a) + std::min(255.0, s[i * 4 + 1] * inv_a) +
                                     std::min(255.0, s[i * 4 + 2] * inv_a)) / 3.0;
                fg_sum += luma; fg_cnt++;
                if (a < 255) { edge_sum += luma; edge_cnt++; }
            }
            const double ref = edge_cnt > 0 ? edge_sum / (double)edge_cnt : (fg_cnt > 0 ? fg_sum / (double)fg_cnt : 0.0);
            bg = (edge_cnt > 0 || fg_cnt > 0) && ref > 220.0 ? 0 : 255;
        }

        out.allocate_bgr(w, h);
        uint8_t* t = out.owned.data();
        if (!has_alpha) {
            for (size_t i = 0; i < n; i++) {
                t[0] = s[2]; t[1] = s[1]; t[2] = s[0]; s += 4; t += 3;
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                int inv_a = 255 - (int)s[3];
                int add = (bg * inv_a + 127) / 255;
                t[0] = (uint8_t)std::min(255, (int)s[2] + add);
                t[1] = (uint8_t)std::min(255, (int)s[1] + add);
                t[2] = (uint8_t)std::min(255, (int)s[0] + add);
                s += 4; t += 3;
            }
        }
        return true;
    }
}

static bool decode_bytes(const uint8_t* buf, size_t len, ImageView& out, bool half_decode, std::string& err) {
    if (!buf || len < 4) { err = "Empty or truncated image bytes"; return false; }
    out.coord_sx = 1.0f;
    out.coord_sy = 1.0f;
    int orient = read_exif_orientation(buf, len);
    bool ok = false;
    if (buf[0] == 0xFF && buf[1] == 0xD8) {
        thread_local TjHolder tj;
        int w = 0, h = 0, subsamp = 0, cs = 0;
        if (tj.h && tjDecompressHeader3(tj.h, buf, (unsigned long)len, &w, &h, &subsamp, &cs) == 0 && w > 0 && h > 0) {
            if (!validate_dims(w, h, err)) return false;
            // Even a flat grayscale progressive JPEG spends about one bit per 8x8 block on its DC
            // codes, i.e. >= 1 byte per 512 pixels. Data far below that cannot be a complete image,
            // so reject it before allocating the full-size output buffer.
            if ((int64_t)len * 1024 < (int64_t)w * (int64_t)h) {
                err = "Truncated JPEG: " + std::to_string(len) + " bytes cannot hold a " +
                      std::to_string(w) + "x" + std::to_string(h) + " image";
                return false;
            }
            int dw = w, dh = h;
            if (half_decode && std::max(w, h) > 2000) {
                tjscalingfactor sf = {1, 2};
                dw = TJSCALED(w, sf); dh = TJSCALED(h, sf);
            }
            out.allocate_bgr(dw, dh);
            int rc = tjDecompress2(tj.h, buf, (unsigned long)len, out.owned.data(),
                                   dw, 0, dh, TJPF_BGR, 0);
            bool accept = (rc == 0);
            if (!accept && tjGetErrorCode(tj.h) == TJERR_WARNING) {
                // libjpeg-turbo pads a truncated scan and only warns. Accept that for an ordinary
                // truncated file, but not when a few bytes declare a huge image: that is a
                // decompression bomb (e.g. 691 bytes declaring 32768x6103), not a damaged photo.
                if ((int64_t)len * 256 < (int64_t)w * (int64_t)h) {
                    err = "Truncated JPEG: " + std::to_string(len) + " bytes cannot hold a " +
                          std::to_string(w) + "x" + std::to_string(h) + " image";
                    return false;
                }
                accept = true;
            }
            if (accept) {
                ok = true;
                out.coord_sx = (float)w / (float)dw;
                out.coord_sy = (float)h / (float)dh;
            }
        }
    }
    if (!ok) {
        if (!decode_imageio_bytes(buf, len, out, err)) return false;
    }
    if (orient != 1) {
        apply_exif_orientation(out, orient);
    }
    return true;
}

static constexpr int64_t kMaxFileBytes = 1LL << 30;  // 1 GiB: far above any supported encoded image

static bool decode_file(const std::string& path, ImageView& out, bool half_decode, std::string& err) {
    if (path.empty()) { err = "Empty file path"; return false; }
    // O_NONBLOCK so that opening a FIFO cannot hang; fstat then rejects anything but a regular file.
    int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) { err = "Cannot open file: " + path + " (" + std::strerror(errno) + ")"; return false; }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "Not a regular file: " + path;
        return false;
    }
    if (st.st_size <= 4) { ::close(fd); err = "File is empty or too small: " + path; return false; }
    if ((int64_t)st.st_size > kMaxFileBytes) {
        ::close(fd);
        err = "File too large (" + std::to_string((long long)st.st_size) + " bytes, limit " +
              std::to_string((long long)kMaxFileBytes) + "): " + path;
        return false;
    }
    std::vector<uint8_t> buf((size_t)st.st_size);
    size_t got = 0;
    while (got < buf.size()) {
        ssize_t r = ::read(fd, buf.data() + got, buf.size() - got);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            break;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    ::close(fd);
    if (got != buf.size()) { err = "Failed to read file: " + path; return false; }
    return decode_bytes(buf.data(), buf.size(), out, half_decode, err);
}

// ------------------------------------------------------------------ 几何（已验证，保持不变）
struct Pt { float x, y; };
static inline float dist(Pt a, Pt b) { return std::hypot(a.x - b.x, a.y - b.y); }
struct Box { Pt p[4]; };
struct Line { Box box; std::string text; float score = 0; };

static bool min_area_rect(std::vector<Pt> p, Pt box[4], float& rw, float& rh) {
    std::sort(p.begin(), p.end(), [](Pt a, Pt b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    p.erase(std::unique(p.begin(), p.end(), [](Pt a, Pt b) { return a.x == b.x && a.y == b.y; }), p.end());
    int n = (int)p.size();
    if (n == 0) return false;
    if (n < 3) {
        Pt a = p[0], b = p[n - 1];
        box[0] = box[3] = a; box[1] = box[2] = b;
        rw = dist(a, b); rh = 0;
        return true;
    }
    std::vector<Pt> h(2 * n);
    int k = 0;
    auto cross = [](Pt o, Pt a, Pt b) { return (double)(a.x - o.x) * (b.y - o.y) - (double)(a.y - o.y) * (b.x - o.x); };
    for (int i = 0; i < n; i++) { while (k >= 2 && cross(h[k - 2], h[k - 1], p[i]) <= 0) k--; h[k++] = p[i]; }
    for (int i = n - 2, t = k + 1; i >= 0; i--) { while (k >= t && cross(h[k - 2], h[k - 1], p[i]) <= 0) k--; h[k++] = p[i]; }
    h.resize(k - 1);
    int m = (int)h.size();
    if (m < 3) {
        Pt a = h[0], b = h[m - 1];
        box[0] = box[3] = a; box[1] = box[2] = b;
        rw = dist(a, b); rh = 0;
        return true;
    }
    double best = 1e300;
    for (int i = 0; i < m; i++) {
        Pt a = h[i], b = h[(i + 1) % m];
        double ex = b.x - a.x, ey = b.y - a.y, len = std::hypot(ex, ey);
        if (len < 1e-9) continue;
        ex /= len; ey /= len;
        double mn = 1e300, mx = -1e300, vn = 1e300, vx = -1e300;
        for (int j = 0; j < m; j++) {
            double dx = h[j].x - a.x, dy = h[j].y - a.y;
            double u = dx * ex + dy * ey, v = -dx * ey + dy * ex;
            mn = std::min(mn, u); mx = std::max(mx, u); vn = std::min(vn, v); vx = std::max(vx, v);
        }
        double area = (mx - mn) * (vx - vn);
        if (area < best) {
            best = area;
            rw = (float)(mx - mn); rh = (float)(vx - vn);
            double nx = -ey, ny = ex;
            box[0] = {(float)(a.x + ex * mn + nx * vn), (float)(a.y + ey * mn + ny * vn)};
            box[1] = {(float)(a.x + ex * mx + nx * vn), (float)(a.y + ey * mx + ny * vn)};
            box[2] = {(float)(a.x + ex * mx + nx * vx), (float)(a.y + ey * mx + ny * vx)};
            box[3] = {(float)(a.x + ex * mn + nx * vx), (float)(a.y + ey * mn + ny * vx)};
        }
    }
    return true;
}

static void order_box(Pt b[4]) {
    std::sort(b, b + 4, [](Pt p, Pt q) { return p.x < q.x; });
    Pt tl, bl, tr, br;
    if (b[1].y > b[0].y) { tl = b[0]; bl = b[1]; } else { tl = b[1]; bl = b[0]; }
    if (b[3].y > b[2].y) { tr = b[2]; br = b[3]; } else { tr = b[3]; br = b[2]; }
    b[0] = tl; b[1] = tr; b[2] = br; b[3] = bl;
}

static void sort_boxes_reading_order(std::vector<Box>& boxes) {
    auto box_cy = [](const Box& b) {
        return 0.25f * (b.p[0].y + b.p[1].y + b.p[2].y + b.p[3].y);
    };
    auto box_h = [](const Box& b) {
        float y0 = std::min({b.p[0].y, b.p[1].y, b.p[2].y, b.p[3].y});
        float y1 = std::max({b.p[0].y, b.p[1].y, b.p[2].y, b.p[3].y});
        return std::max(1.0f, y1 - y0);
    };
    std::stable_sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
        return a.p[0].y < b.p[0].y || (a.p[0].y == b.p[0].y && a.p[0].x < b.p[0].x);
    });
    for (int i = 0; i + 1 < (int)boxes.size(); i++) {
        for (int j = i; j >= 0; j--) {
            float thr = std::max(10.0f, 0.5f * std::min(box_h(boxes[j]), box_h(boxes[j + 1])));
            if (std::fabs(box_cy(boxes[j + 1]) - box_cy(boxes[j])) < thr &&
                boxes[j + 1].p[0].x < boxes[j].p[0].x)
                std::swap(boxes[j], boxes[j + 1]);
            else
                break;
        }
    }
}

// ------------------------------------------------------------------ 融合预处理（已验证对齐 Paddle，保持不变）
static void det_preprocess_to_fp16(const ImageView& img, int rw, int rh, int pad_w, int pad_h,
                                   __fp16* dst_base, size_t stride_c, size_t stride_h,
                                   bool parallel = true) {
    static const float mean[3] = {0.485f, 0.456f, 0.406f};
    static const float stdv[3] = {0.229f, 0.224f, 0.225f};
    const float a0 = 1.0f / 255.0f / stdv[0], b0 = -mean[0] / stdv[0];
    const float a1 = 1.0f / 255.0f / stdv[1], b1 = -mean[1] / stdv[1];
    const float a2 = 1.0f / 255.0f / stdv[2], b2 = -mean[2] / stdv[2];
    const int c_map0 = img.is_rgb ? 2 : 0;  // PaddleOCR expects BGR channel order
    const int c_map1 = 1;
    const int c_map2 = img.is_rgb ? 0 : 2;

    __fp16* c0 = dst_base;
    __fp16* c1 = dst_base + stride_c;
    __fp16* c2 = dst_base + stride_c * 2;

    // 用图像四周边框像素均值作为静态桶补边值（避免 0.0 中灰补边在纯白/纯黑空白页上制造假边缘）
    double sum_b0 = 0.0, sum_b1 = 0.0, sum_b2 = 0.0;
    size_t cnt_b = 0;
    if (img.w > 0 && img.h > 0) {
        const uint8_t* top_r = img.row(0);
        const uint8_t* bot_r = img.row(img.h - 1);
        int step_x = std::max(1, img.w / 64);
        for (int x = 0; x < img.w; x += step_x) {
            int o = x * 3;
            sum_b0 += top_r[o + c_map0] + bot_r[o + c_map0];
            sum_b1 += top_r[o + c_map1] + bot_r[o + c_map1];
            sum_b2 += top_r[o + c_map2] + bot_r[o + c_map2];
            cnt_b += 2;
        }
        int step_y = std::max(1, img.h / 64);
        for (int y = 0; y < img.h; y += step_y) {
            const uint8_t* rr = img.row(y);
            int o_r = (img.w - 1) * 3;
            sum_b0 += rr[c_map0] + rr[o_r + c_map0];
            sum_b1 += rr[c_map1] + rr[o_r + c_map1];
            sum_b2 += rr[c_map2] + rr[o_r + c_map2];
            cnt_b += 2;
        }
    }
    const __fp16 pad_v0 = (__fp16)((cnt_b ? (float)(sum_b0 / cnt_b) : 255.0f) * a0 + b0);
    const __fp16 pad_v1 = (__fp16)((cnt_b ? (float)(sum_b1 / cnt_b) : 255.0f) * a1 + b1);
    const __fp16 pad_v2 = (__fp16)((cnt_b ? (float)(sum_b2 / cnt_b) : 255.0f) * a2 + b2);

    std::vector<int> x0(rw), x1(rw);
    std::vector<float> fx(rw);
    double sx = (double)img.w / rw, sy = (double)img.h / rh;
    for (int x = 0; x < rw; x++) {
        double f = (x + 0.5) * sx - 0.5;
        int i = (int)std::floor(f);
        float a = (float)(f - i);
        if (i < 0) { i = 0; a = 0; }
        if (i >= img.w - 1) { i = img.w - 1; a = 0; }
        x0[x] = i * 3;
        x1[x] = std::min(i + 1, img.w - 1) * 3;
        fx[x] = a;
    }
    const int* x0_p = x0.data();
    const int* x1_p = x1.data();
    const float* fx_p = fx.data();
    auto process_rows = [&](int y_begin, int y_end) {
        for (int y = y_begin; y < y_end; y++) {
            double f = (y + 0.5) * sy - 0.5;
            int i = (int)std::floor(f);
            float b = (float)(f - i);
            if (i < 0) { i = 0; b = 0; }
            if (i >= img.h - 1) { i = img.h - 1; b = 0; }
            const uint8_t* r0 = img.row(i);
            const uint8_t* r1 = img.row(std::min(i + 1, img.h - 1));
            size_t row_off = (size_t)y * stride_h;
            __fp16* d0 = c0 + row_off;
            __fp16* d1 = c1 + row_off;
            __fp16* d2 = c2 + row_off;
            for (int x = 0; x < rw; x++) {
                float a = fx_p[x];
                int i0 = x0_p[x], i1 = x1_p[x];
                float v0 = r0[i0 + c_map0] + (r0[i1 + c_map0] - r0[i0 + c_map0]) * a;
                float w0 = r1[i0 + c_map0] + (r1[i1 + c_map0] - r1[i0 + c_map0]) * a;
                d0[x] = (__fp16)((v0 + (w0 - v0) * b) * a0 + b0);

                float v1 = r0[i0 + c_map1] + (r0[i1 + c_map1] - r0[i0 + c_map1]) * a;
                float w1 = r1[i0 + c_map1] + (r1[i1 + c_map1] - r1[i0 + c_map1]) * a;
                d1[x] = (__fp16)((v1 + (w1 - v1) * b) * a1 + b1);

                float v2 = r0[i0 + c_map2] + (r0[i1 + c_map2] - r0[i0 + c_map2]) * a;
                float w2 = r1[i0 + c_map2] + (r1[i1 + c_map2] - r1[i0 + c_map2]) * a;
                d2[x] = (__fp16)((v2 + (w2 - v2) * b) * a2 + b2);
            }
            if (pad_w > rw) {
                std::fill(d0 + rw, d0 + pad_w, pad_v0);
                std::fill(d1 + rw, d1 + pad_w, pad_v1);
                std::fill(d2 + rw, d2 + pad_w, pad_v2);
            }
        }
    };
    if (parallel && rh >= 128) {
        constexpr size_t kStrips = 4;
        dispatch_apply(kStrips, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {
            int yb = (int)((size_t)rh * s / kStrips);
            int ye = (int)((size_t)rh * (s + 1) / kStrips);
            process_rows(yb, ye);
        });
    } else {
        process_rows(0, rh);
    }
    for (int y = rh; y < pad_h; y++) {
        size_t row_off = (size_t)y * stride_h;
        std::fill(c0 + row_off, c0 + row_off + pad_w, pad_v0);
        std::fill(c1 + row_off, c1 + row_off + pad_w, pad_v1);
        std::fill(c2 + row_off, c2 + row_off + pad_w, pad_v2);
    }
}

template <typename OutT>
static void fused_crop_resize_norm(const ImageView& img, const Box& box, int rec_h, int rw, int bucket_w, OutT* dst_base) {
    std::vector<Pt> pts(box.p, box.p + 4);
    Pt b[4]; float bw, bh;
    if (!min_area_rect(pts, b, bw, bh)) {
        std::memset(dst_base, 0, (size_t)3 * rec_h * bucket_w * sizeof(OutT));
        return;
    }
    order_box(b);
    float cw = std::max(dist(b[0], b[1]), dist(b[2], b[3]));
    float ch = std::max(dist(b[0], b[3]), dist(b[1], b[2]));
    if (cw < 1.f || ch < 1.f) {
        std::memset(dst_base, 0, (size_t)3 * rec_h * bucket_w * sizeof(OutT));
        return;
    }
    bool vertical = (ch / cw >= 1.5f);
    float origin_x, origin_y, du_x, du_y, dv_x, dv_y;
    if (!vertical) {
        float ex = (b[1].x - b[0].x) / rw, ey = (b[1].y - b[0].y) / rw;
        float fx = (b[3].x - b[0].x) / rec_h, fy = (b[3].y - b[0].y) / rec_h;
        du_x = ex; du_y = ey; dv_x = fx; dv_y = fy;
        origin_x = b[0].x + 0.5f * (ex + fx) - 0.5f * ((b[1].x - b[0].x) / cw + (b[3].x - b[0].x) / ch);
        origin_y = b[0].y + 0.5f * (ey + fy) - 0.5f * ((b[1].y - b[0].y) / cw + (b[3].y - b[0].y) / ch);
    } else {
        float ex = (b[3].x - b[0].x) / rw, ey = (b[3].y - b[0].y) / rw;
        float fx = -(b[1].x - b[0].x) / rec_h, fy = -(b[1].y - b[0].y) / rec_h;
        du_x = ex; du_y = ey; dv_x = fx; dv_y = fy;
        origin_x = b[1].x + 0.5f * (ex + fx);
        origin_y = b[1].y + 0.5f * (ey + fy);
    }
    const int cm0 = img.is_rgb ? 2 : 0;
    const int cm1 = 1;
    const int cm2 = img.is_rgb ? 0 : 2;
    const size_t plane = (size_t)rec_h * bucket_w;
    OutT* c0 = dst_base;
    OutT* c1 = dst_base + plane;
    OutT* c2 = dst_base + plane * 2;
    const float kScale = 1.0f / 127.5f;
    const int wm1 = img.w - 1, hm1 = img.h - 1;

    if (std::fabs(du_y) < 1e-4f && std::fabs(dv_x) < 1e-4f) {
        std::vector<int> ix0(rw), ix1(rw);
        std::vector<float> wx(rw);
        for (int x = 0; x < rw; x++) {
            float sx = origin_x + du_x * x;
            int i = (int)std::floor(sx);
            float a = sx - i;
            if (i < 0) { i = 0; a = 0; }
            if (i >= wm1) { i = wm1; a = 0; }
            ix0[x] = i * 3; ix1[x] = std::min(i + 1, wm1) * 3; wx[x] = a;
        }
        for (int y = 0; y < rec_h; y++) {
            float sy = origin_y + dv_y * y;
            int j = (int)std::floor(sy);
            float b_f = sy - j;
            if (j < 0) { j = 0; b_f = 0; }
            if (j >= hm1) { j = hm1; b_f = 0; }
            const uint8_t* r0 = img.row(j);
            const uint8_t* r1 = img.row(std::min(j + 1, hm1));
            size_t row = (size_t)y * bucket_w;
            OutT* d0 = c0 + row; OutT* d1 = c1 + row; OutT* d2 = c2 + row;
            for (int x = 0; x < rw; x++) {
                int p0 = ix0[x], p1 = ix1[x];
                float a = wx[x];
                float t0 = r0[p0 + cm0] + (r0[p1 + cm0] - r0[p0 + cm0]) * a;
                float u0 = r1[p0 + cm0] + (r1[p1 + cm0] - r1[p0 + cm0]) * a;
                d0[x] = (OutT)((t0 + (u0 - t0) * b_f) * kScale - 1.0f);

                float t1 = r0[p0 + cm1] + (r0[p1 + cm1] - r0[p0 + cm1]) * a;
                float u1 = r1[p0 + cm1] + (r1[p1 + cm1] - r1[p0 + cm1]) * a;
                d1[x] = (OutT)((t1 + (u1 - t1) * b_f) * kScale - 1.0f);

                float t2 = r0[p0 + cm2] + (r0[p1 + cm2] - r0[p0 + cm2]) * a;
                float u2 = r1[p0 + cm2] + (r1[p1 + cm2] - r1[p0 + cm2]) * a;
                d2[x] = (OutT)((t2 + (u2 - t2) * b_f) * kScale - 1.0f);
            }
            if (bucket_w > rw) {
                std::memset(d0 + rw, 0, (size_t)(bucket_w - rw) * sizeof(OutT));
                std::memset(d1 + rw, 0, (size_t)(bucket_w - rw) * sizeof(OutT));
                std::memset(d2 + rw, 0, (size_t)(bucket_w - rw) * sizeof(OutT));
            }
        }
        return;
    }
    const int cmap[3] = {cm0, cm1, cm2};
    for (int y = 0; y < rec_h; y++) {
        size_t row = (size_t)y * bucket_w;
        OutT* d0 = c0 + row; OutT* d1 = c1 + row; OutT* d2 = c2 + row;
        float base_x = origin_x + dv_x * y, base_y = origin_y + dv_y * y;
        for (int x = 0; x < rw; x++) {
            float sx = base_x + du_x * x, sy = base_y + du_y * x;
            int ix = (int)std::floor(sx), iy = (int)std::floor(sy);
            float a = sx - ix, b_f = sy - iy;
            if (ix < 0) { ix = 0; a = 0; } else if (ix >= wm1) { ix = wm1; a = 0; }
            if (iy < 0) { iy = 0; b_f = 0; } else if (iy >= hm1) { iy = hm1; b_f = 0; }
            const uint8_t* p00 = img.px(ix, iy);
            const uint8_t* p10 = img.px(std::min(ix + 1, wm1), iy);
            const uint8_t* p01 = img.px(ix, std::min(iy + 1, hm1));
            const uint8_t* p11 = img.px(std::min(ix + 1, wm1), std::min(iy + 1, hm1));
            for (int c = 0; c < 3; c++) {
                int sc = cmap[c];
                float top = p00[sc] + (p10[sc] - p00[sc]) * a;
                float bot = p01[sc] + (p11[sc] - p01[sc]) * a;
                OutT v = (OutT)((top + (bot - top) * b_f) * kScale - 1.0f);
                if (c == 0) d0[x] = v; else if (c == 1) d1[x] = v; else d2[x] = v;
            }
        }
        if (bucket_w > rw) {
            std::memset(d0 + rw, 0, (size_t)(bucket_w - rw) * sizeof(OutT));
            std::memset(d1 + rw, 0, (size_t)(bucket_w - rw) * sizeof(OutT));
            std::memset(d2 + rw, 0, (size_t)(bucket_w - rw) * sizeof(OutT));
        }
    }
}

// ------------------------------------------------------------------ CoreML 编译缓存（~/Library/Caches，内容哈希 + 原子 rename）
static std::string hash_mlpackage_dir(NSString* dirPath) {
    NSFileManager* fm = [NSFileManager defaultManager];
    NSDirectoryEnumerator* en = [fm enumeratorAtPath:dirPath];
    NSMutableArray<NSString*>* rels = [NSMutableArray array];
    NSString* rel = nil;
    while ((rel = [en nextObject]) != nil) {
        NSString* full = [dirPath stringByAppendingPathComponent:rel];
        BOOL isDir = NO;
        if ([fm fileExistsAtPath:full isDirectory:&isDir] && !isDir) {
            [rels addObject:rel];
        }
    }
    [rels sortUsingSelector:@selector(compare:)];

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    std::vector<uint8_t> buf(65536);
    for (NSString* r in rels) {
        const char* rutf = r.UTF8String;
        CC_SHA256_Update(&ctx, rutf, (CC_LONG)std::strlen(rutf));
        CC_SHA256_Update(&ctx, "\0", 1);
        NSString* full = [dirPath stringByAppendingPathComponent:r];
        FILE* f = fopen(full.fileSystemRepresentation, "rb");
        if (!f) continue;
        size_t n = 0;
        while ((n = fread(buf.data(), 1, buf.size(), f)) > 0) {
            CC_SHA256_Update(&ctx, buf.data(), (CC_LONG)n);
        }
        fclose(f);
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[17];
    for (int i = 0; i < 8; i++) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    hex[16] = '\0';
    return std::string(hex);
}

static NSString* get_mlmodelc_cache_root() {
    const char* env = std::getenv("SILICON_OCR_CACHE_DIR");
    if (env && *env) {
        return [[NSString stringWithUTF8String:env] stringByAppendingPathComponent:@"mlmodelc"];
    }
    NSArray<NSString*>* paths = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    NSString* base = paths.count > 0 ? paths[0] : NSTemporaryDirectory();
    return [[base stringByAppendingPathComponent:@"silicon-ocr"] stringByAppendingPathComponent:@"mlmodelc"];
}

static bool coreml_model_exists(const std::string& pkg_path) {
    @autoreleasepool {
        NSFileManager* fm = [NSFileManager defaultManager];
        NSString* srcStr = [NSString stringWithUTF8String:pkg_path.c_str()];
        if ([fm fileExistsAtPath:srcStr]) return true;
        if ([srcStr hasSuffix:@".mlpackage"]) {
            NSString* alt = [[srcStr substringToIndex:srcStr.length - 10] stringByAppendingString:@".mlmodelc"];
            if ([fm fileExistsAtPath:alt]) return true;
        }
        return false;
    }
}

static NSURL* ensure_compiled_coreml(const std::string& pkg_path, std::vector<std::string>& ephemeral_cleanup) {
    @autoreleasepool {
        NSFileManager* fm = [NSFileManager defaultManager];
        NSString* srcStr = [NSString stringWithUTF8String:pkg_path.c_str()];

        if ([srcStr hasSuffix:@".mlmodelc"]) {
            return [fm fileExistsAtPath:srcStr] ? [NSURL fileURLWithPath:srcStr] : nil;
        }
        // 如果 .mlpackage 不存在，兼容已有 .mlmodelc 预编译目录
        if (![fm fileExistsAtPath:srcStr]) {
            if ([srcStr hasSuffix:@".mlpackage"]) {
                NSString* alt = [[srcStr substringToIndex:srcStr.length - 10] stringByAppendingString:@".mlmodelc"];
                if ([fm fileExistsAtPath:alt]) return [NSURL fileURLWithPath:alt];
            }
            return nil;
        }

        NSString* stem = [[srcStr lastPathComponent] stringByDeletingPathExtension];
        std::string content_hash = hash_mlpackage_dir(srcStr);
        NSString* cacheRoot = get_mlmodelc_cache_root();
        NSString* cacheName = [NSString stringWithFormat:@"%@_%s.mlmodelc", stem, content_hash.c_str()];
        NSString* cacheStr = [cacheRoot stringByAppendingPathComponent:cacheName];

        BOOL isDir = NO;
        if ([fm fileExistsAtPath:cacheStr isDirectory:&isDir] && isDir) {
            return [NSURL fileURLWithPath:cacheStr];
        }

        NSError* err = nil;
        NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:srcStr] error:&err];
        if (!tmp || err) return nil;

        BOOL dirOk = [fm createDirectoryAtPath:cacheRoot withIntermediateDirectories:YES attributes:nil error:&err];
        if (dirOk) {
            uint64_t tid = 0;
            pthread_threadid_np(nullptr, &tid);
            NSString* stageStr = [NSString stringWithFormat:@"%@.tmp.%d.%llu", cacheStr, (int)getpid(), (unsigned long long)tid];
            [fm removeItemAtPath:stageStr error:nil];
            err = nil;
            if ([fm copyItemAtURL:tmp toURL:[NSURL fileURLWithPath:stageStr] error:&err]) {
                if (::rename(stageStr.fileSystemRepresentation, cacheStr.fileSystemRepresentation) == 0) {
                    [fm removeItemAtURL:tmp error:nil];
                    return [NSURL fileURLWithPath:cacheStr];
                }
                // 另一进程并发完成 rename：清理 staging，直接复用现有缓存
                [fm removeItemAtPath:stageStr error:nil];
                if ([fm fileExistsAtPath:cacheStr isDirectory:&isDir] && isDir) {
                    [fm removeItemAtURL:tmp error:nil];
                    return [NSURL fileURLWithPath:cacheStr];
                }
            } else {
                [fm removeItemAtPath:stageStr error:nil];
            }
        }
        // 缓存目录不可写等异常情况：退回直接使用本次编译的临时目录
        ephemeral_cleanup.push_back(tmp.path.UTF8String);
        return tmp;
    }
}

struct CoreMLStatic {
    MLModel* model = nil;
    bool loaded = false;
    bool load(NSURL* url, MLComputeUnits units) {
        if (!url) return false;
        @autoreleasepool {
            MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = units;
            NSError* err = nil;
            model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            loaded = (model != nil && err == nil);
            return loaded;
        }
    }
};

struct MnnNet {
    std::shared_ptr<Executor> exe;
    std::shared_ptr<Executor::RuntimeManager> rt;
    std::shared_ptr<Module> mod;

    bool load_root(const std::string& path, int threads, bool fp16) {
        BackendConfig bc;
        bc.precision = fp16 ? BackendConfig::Precision_Low : BackendConfig::Precision_High;
        bc.power = BackendConfig::Power_High;
        exe = Executor::newExecutor(MNN_FORWARD_CPU, bc, threads);
        ExecutorScope scope(exe);
        ScheduleConfig sc;
        sc.type = MNN_FORWARD_CPU; sc.numThread = threads; sc.backendConfig = &bc;
        rt.reset(Executor::RuntimeManager::createRuntimeManager(sc));
        Module::Config mc; mc.shapeMutable = true;
        mod.reset(Module::load({"x"}, {"fetch_name_0"}, path.c_str(), rt, &mc));
        return mod != nullptr;
    }

    bool clone_from(const MnnNet& src, int threads, bool fp16) {
        BackendConfig bc;
        bc.precision = fp16 ? BackendConfig::Precision_Low : BackendConfig::Precision_High;
        bc.power = BackendConfig::Power_High;
        exe = Executor::newExecutor(MNN_FORWARD_CPU, bc, threads);
        ExecutorScope scope(exe);
        ScheduleConfig sc;
        sc.type = MNN_FORWARD_CPU; sc.numThread = threads; sc.backendConfig = &bc;
        rt.reset(Executor::RuntimeManager::createRuntimeManager(sc));
        mod.reset(Module::clone(src.mod.get(), true));
        return mod != nullptr;
    }

    VARP run(const float* x, size_t count, int n, int c, int h, int w) {
        ExecutorScope scope(exe);
        auto in = _Input({n, c, h, w}, NCHW, halide_type_of<float>());
        std::memcpy(in->writeMap<float>(), x, count * sizeof(float));
        auto outs = mod->onForward({in});
        return outs.empty() ? nullptr : outs[0];
    }
};

// ------------------------------------------------------------------ 静态检测桶 & 识别桶
struct DetBucketSpec { int h; int w; const char* fname; };
static constexpr DetBucketSpec kDetBuckets[] = {
    {640,  640,  "det_640x640.mlpackage"},
    {640,  960,  "det_640x960.mlpackage"},
    {960,  640,  "det_960x640.mlpackage"},
    {1280, 896,  "det_1280x896.mlpackage"},
    {896,  1280, "det_896x1280.mlpackage"},
    {1280, 1280, "det_1280x1280.mlpackage"},
};
static constexpr int kNumDetBuckets = 6;

struct RecBucketSpec { int b; int w; const char* fname; };
static constexpr RecBucketSpec kRecBig[3] = {
    {16, 320,  "rec_16x320.mlpackage"},
    {16, 640,  "rec_16x640.mlpackage"},
    {8,  1280, "rec_8x1280.mlpackage"},
};
static constexpr RecBucketSpec kRecSmall[3] = {
    {4, 320,  "rec_4x320.mlpackage"},
    {4, 640,  "rec_4x640.mlpackage"},
    {2, 1280, "rec_2x1280.mlpackage"},
};
static constexpr RecBucketSpec kSRecBig[3] = {
    {16, 320,  "srec_16x320.mlpackage"},
    {16, 640,  "srec_16x640.mlpackage"},
    {8,  1280, "srec_8x1280.mlpackage"},
};
static constexpr RecBucketSpec kSRecSmall[3] = {
    {4, 320,  "srec_4x320.mlpackage"},
    {4, 640,  "srec_4x640.mlpackage"},
    {2, 1280, "srec_2x1280.mlpackage"},
};

static void ctc_decode_from_idx(const int32_t* idx_row, const __fp16* prob_row, int T,
                                const std::vector<std::string>& chars,
                                std::string& text, float& score, float& minp) {
    text.clear();
    int prev = -1, n = 0;
    double sum = 0.0;
    float mn = 1.0f;
    int nchars = (int)chars.size();
    for (int t = 0; t < T; t++) {
        int best = idx_row[t];
        if (best != 0 && best != prev) {
            if (best - 1 < nchars) text += chars[best - 1];
            float p = (float)prob_row[t];
            sum += p; n++;
            if (p < mn) mn = p;
        }
        prev = best;
    }
    score = n ? (float)(sum / n) : 0.f;
    minp = n ? mn : 0.f;
}

static void run_mnn_rec_line(const ImageView& img, const Box& box, MnnNet& net,
                             int rec_h, int rec_w, int rec_max_w,
                             const std::vector<std::string>& chars,
                             std::string& text, float& score, float& minp) {
    text.clear(); score = 0.f; minp = 0.f;
    float cw = std::max(dist(box.p[0], box.p[1]), dist(box.p[2], box.p[3]));
    float ch = std::max(dist(box.p[0], box.p[3]), dist(box.p[1], box.p[2]));
    if (cw < 1.f || ch < 1.f) return;
    double ratio = (ch / cw >= 1.5f) ? (double)ch / cw : (double)cw / ch;
    int img_w = std::min((int)(rec_h * std::max((double)rec_w / rec_h, ratio)), rec_max_w);
    int rw = std::max(1, std::min(img_w, (int)std::ceil(rec_h * ratio)));
    thread_local std::vector<float> buf;
    size_t need = (size_t)3 * rec_h * img_w;
    if (buf.size() < need) buf.resize(need);
    fused_crop_resize_norm<float>(img, box, rec_h, rw, img_w, buf.data());

    ExecutorScope scope(net.exe);
    VARP out = net.run(buf.data(), need, 1, 3, rec_h, img_w);
    if (out == nullptr) throw std::runtime_error("MNN recognition forward returned null");
    auto info = out->getInfo();
    const float* p = out->readMap<float>();
    if (!info || info->dim.size() != 3 || !p) throw std::runtime_error("MNN recognition output shape invalid");
    int T = info->dim[1], C = info->dim[2];
    int prev = -1, n = 0;
    double sum = 0;
    float mn = 1.f;
    for (int t = 0; t < T; t++) {
        const float* row = p + (size_t)t * C;
        int best = 0; float bv = row[0];
        for (int c = 1; c < C; c++) if (row[c] > bv) { bv = row[c]; best = c; }
        if (best != 0 && best != prev) {
            if (best - 1 < (int)chars.size()) text += chars[best - 1];
            sum += bv; n++;
            if (bv < mn) mn = bv;
        }
        prev = best;
    }
    score = n ? (float)(sum / n) : 0.f;
    minp = n ? mn : 0.f;
}

template <typename T>
struct BoundedQueue {
    std::mutex mu;
    std::condition_variable cv_push, cv_pop;
    std::deque<T> q;
    size_t cap;
    bool closed = false;
    explicit BoundedQueue(size_t c = 64) : cap(c) {}
    void push(T item) {
        std::unique_lock<std::mutex> lk(mu);
        cv_push.wait(lk, [&] { return q.size() < cap || closed; });
        if (closed) return;
        q.push_back(std::move(item));
        cv_pop.notify_one();
    }
    bool pop(T& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv_pop.wait(lk, [&] { return !q.empty() || closed; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        cv_push.notify_one();
        return true;
    }
    void close() {
        { std::lock_guard<std::mutex> lk(mu); closed = true; }
        cv_pop.notify_all();
        cv_push.notify_all();
    }
};

static void run_coreml_rec_batch(MLModel* model, MLMultiArray* in_arr,
                                 const __fp16* src_all, int B, int W, int valid_n,
                                 const std::vector<std::string>& chars,
                                 std::vector<std::string>& out_texts,
                                 std::vector<float>& out_scores,
                                 std::vector<float>& out_minps) {
    if (!model || !in_arr) throw std::runtime_error("CoreML recognition model or input buffer is null");
    out_texts.resize(valid_n);
    out_scores.assign(valid_n, 0.f);
    out_minps.assign(valid_n, 0.f);
    const size_t total_elems = (size_t)B * 3 * 48 * W;
    @autoreleasepool {
        if (src_all != nullptr) {
            [in_arr getMutableBytesWithHandler:^(void* mutableBytes, NSInteger, NSArray<NSNumber*>* strides) {
                const size_t s0 = (size_t)strides[0].longLongValue;
                const size_t s1 = (size_t)strides[1].longLongValue;
                const size_t s2 = (size_t)strides[2].longLongValue;
                __fp16* dst_all = (__fp16*)mutableBytes;
                if (s2 == (size_t)W && s1 == (size_t)48 * W && s0 == (size_t)3 * 48 * W) {
                    std::memcpy(dst_all, src_all, total_elems * sizeof(__fp16));
                } else {
                    size_t one_src = (size_t)3 * 48 * W, plane_src = (size_t)48 * W;
                    for (int b = 0; b < B; b++)
                        for (int c = 0; c < 3; c++) {
                            const __fp16* sp = src_all + (size_t)b * one_src + (size_t)c * plane_src;
                            __fp16* dp = dst_all + (size_t)b * s0 + (size_t)c * s1;
                            if (s2 == (size_t)W) std::memcpy(dp, sp, plane_src * sizeof(__fp16));
                            else for (int y = 0; y < 48; y++) std::memcpy(dp + (size_t)y * s2, sp + (size_t)y * W, (size_t)W * sizeof(__fp16));
                        }
                }
            }];
        }
        NSError* err = nil;
        MLDictionaryFeatureProvider* fp = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"x": [MLFeatureValue featureValueWithMultiArray:in_arr]}
                         error:&err];
        if (!fp || err) {
            throw std::runtime_error(std::string("CoreML feature provider error: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        id<MLFeatureProvider> out = [model predictionFromFeatures:fp error:&err];
        if (!out || err) {
            throw std::runtime_error(std::string("CoreML rec prediction failed: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));
        }
        MLMultiArray* idx_arr = [out featureValueForName:@"argmax_idx"].multiArrayValue;
        MLMultiArray* prob_arr = [out featureValueForName:@"max_prob"].multiArrayValue;
        if (!idx_arr || !prob_arr) throw std::runtime_error("CoreML rec output missing argmax_idx/max_prob");
        int T = idx_arr.shape[1].intValue;
        size_t idx_s0 = (size_t)idx_arr.strides[0].longLongValue;
        size_t idx_s1 = (size_t)idx_arr.strides[1].longLongValue;
        size_t prob_s0 = (size_t)prob_arr.strides[0].longLongValue;
        size_t prob_s1 = (size_t)prob_arr.strides[1].longLongValue;
        MLMultiArrayDataType pdt = prob_arr.dataType;

        std::vector<int32_t> idx_buf((size_t)valid_n * T);
        std::vector<__fp16> prob_buf((size_t)valid_n * T);
        int32_t* idst = idx_buf.data();
        __fp16* pdst = prob_buf.data();
        [idx_arr getBytesWithHandler:^(const void* bytes, NSInteger) {
            const int32_t* p = (const int32_t*)bytes;
            for (int s = 0; s < valid_n; s++) {
                int32_t* d = idst + (size_t)s * T;
                if (idx_s1 == 1) std::memcpy(d, p + (size_t)s * idx_s0, (size_t)T * sizeof(int32_t));
                else for (int t = 0; t < T; t++) d[t] = p[(size_t)s * idx_s0 + (size_t)t * idx_s1];
            }
        }];
        [prob_arr getBytesWithHandler:^(const void* bytes, NSInteger) {
            if (pdt == MLMultiArrayDataTypeFloat16) {
                const __fp16* p = (const __fp16*)bytes;
                for (int s = 0; s < valid_n; s++) {
                    __fp16* d = pdst + (size_t)s * T;
                    if (prob_s1 == 1) std::memcpy(d, p + (size_t)s * prob_s0, (size_t)T * sizeof(__fp16));
                    else for (int t = 0; t < T; t++) d[t] = p[(size_t)s * prob_s0 + (size_t)t * prob_s1];
                }
            } else {
                const float* p = (const float*)bytes;
                for (int s = 0; s < valid_n; s++) {
                    __fp16* d = pdst + (size_t)s * T;
                    for (int t = 0; t < T; t++) d[t] = (__fp16)p[(size_t)s * prob_s0 + (size_t)t * prob_s1];
                }
            }
        }];
        for (int s = 0; s < valid_n; s++) {
            ctc_decode_from_idx(idst + (size_t)s * T, pdst + (size_t)s * T, T, chars,
                                out_texts[s], out_scores[s], out_minps[s]);
        }
    }
}

static FastOcrResult* pack_result(const std::vector<Line>& lines, double det_ms, double rec_ms, double total_ms,
                                  int status = 0, const std::string& err = "") {
    auto* r = new FastOcrResult();
    r->count = (int)lines.size();
    r->det_ms = det_ms;
    r->rec_ms = rec_ms;
    r->total_ms = total_ms;
    r->status = status;
    r->error = err.empty() ? nullptr : dup_cstr(err);
    if (r->count > 0) {
        r->lines = new FastOcrLine[r->count];
        for (int i = 0; i < r->count; i++) {
            for (int k = 0; k < 4; k++) {
                r->lines[i].box[k * 2 + 0] = lines[i].box.p[k].x;
                r->lines[i].box[k * 2 + 1] = lines[i].box.p[k].y;
            }
            r->lines[i].score = lines[i].score;
            r->lines[i].text = dup_cstr(lines[i].text);
        }
    } else {
        r->lines = nullptr;
    }
    return r;
}

static void free_result_contents(FastOcrResult& r) {
    if (r.lines) {
        for (int i = 0; i < r.count; i++) delete[] r.lines[i].text;
        delete[] r.lines;
        r.lines = nullptr;
        r.count = 0;
    }
    if (r.error) {
        delete[] r.error;
        r.error = nullptr;
    }
}

// ------------------------------------------------------------------ 切块几何辅助
struct AABB {
    float x0, y0, x1, y1;
    float w() const { return std::max(0.f, x1 - x0); }
    float h() const { return std::max(0.f, y1 - y0); }
    float area() const { return w() * h(); }
};

static AABB box_aabb(const Box& b) {
    AABB r{1e30f, 1e30f, -1e30f, -1e30f};
    for (int i = 0; i < 4; i++) {
        r.x0 = std::min(r.x0, b.p[i].x);
        r.y0 = std::min(r.y0, b.p[i].y);
        r.x1 = std::max(r.x1, b.p[i].x);
        r.y1 = std::max(r.y1, b.p[i].y);
    }
    return r;
}

static double polygon_signed_area(const std::vector<Pt>& p) {
    double s = 0.0;
    for (size_t i = 0, n = p.size(); i < n; i++) {
        const Pt& a = p[i];
        const Pt& b = p[(i + 1) % n];
        s += (double)a.x * b.y - (double)b.x * a.y;
    }
    return 0.5 * s;
}

static float quad_area(const Box& b) {
    return (float)std::fabs(polygon_signed_area(std::vector<Pt>(b.p, b.p + 4)));
}

// Area of (convex quad a) ∩ (convex quad b), via Sutherland–Hodgman clipping of a against b.
static float convex_overlap_area(const Box& a, const Box& b) {
    std::vector<Pt> clip(b.p, b.p + 4);
    const double orient = polygon_signed_area(clip) >= 0.0 ? 1.0 : -1.0;
    std::vector<Pt> out(a.p, a.p + 4);
    for (int e = 0; e < 4 && !out.empty(); e++) {
        const Pt c0 = clip[e], c1 = clip[(e + 1) & 3];
        auto side = [&](const Pt& q) {
            return orient * ((double)(c1.x - c0.x) * (q.y - c0.y) - (double)(c1.y - c0.y) * (q.x - c0.x));
        };
        std::vector<Pt> in;
        in.swap(out);
        for (size_t k = 0, n = in.size(); k < n; k++) {
            const Pt cur = in[k], prev = in[(k + n - 1) % n];
            const double sc = side(cur), sp = side(prev);
            if (sc >= 0.0) {
                if (sp < 0.0) {
                    const double t = sp / (sp - sc);
                    out.push_back({(float)(prev.x + (cur.x - prev.x) * t), (float)(prev.y + (cur.y - prev.y) * t)});
                }
                out.push_back(cur);
            } else if (sp >= 0.0) {
                const double t = sp / (sp - sc);
                out.push_back({(float)(prev.x + (cur.x - prev.x) * t), (float)(prev.y + (cur.y - prev.y) * t)});
            }
        }
    }
    return out.size() >= 3 ? (float)std::fabs(polygon_signed_area(out)) : 0.f;
}

static std::vector<std::pair<int, int>> make_axis_tiles(int total, int tile_len, int overlap) {
    std::vector<std::pair<int, int>> out;
    if (tile_len >= total) {
        out.push_back({0, total});
        return out;
    }
    int step = std::max(1, tile_len - overlap);
    for (int s = 0; ; s += step) {
        if (s + tile_len >= total) {
            int last_s = std::max(0, total - tile_len);
            if (out.empty() || out.back().first != last_s) {
                out.push_back({last_s, total - last_s});
            }
            break;
        }
        out.push_back({s, tile_len});
    }
    return out;
}

// RAII 线程守卫：防止异常栈展开时存在未 join 线程导致 std::terminate
struct ThreadGuard {
    std::thread t;
    ThreadGuard() = default;
    explicit ThreadGuard(std::thread&& th) : t(std::move(th)) {}
    ThreadGuard(const ThreadGuard&) = delete;
    ThreadGuard& operator=(const ThreadGuard&) = delete;
    ThreadGuard(ThreadGuard&&) = default;
    ThreadGuard& operator=(ThreadGuard&&) = default;
    void join() { if (t.joinable()) t.join(); }
    ~ThreadGuard() { if (t.joinable()) t.join(); }
};

struct ThreadGroup {
    std::vector<std::thread> threads;
    template <typename Fn>
    void emplace_back(Fn&& fn) { threads.emplace_back(std::forward<Fn>(fn)); }
    void join_all() {
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }
    ~ThreadGroup() { join_all(); }
};

struct ScopeExit {
    std::function<void()> fn;
    ~ScopeExit() { if (fn) fn(); }
};

} // anonymous namespace

// ------------------------------------------------------------------ 引擎主体
struct FastOcrEngine {
    std::string coreml_dir;
    int mode = FASTOCR_MODE_CASCADE;
    int det_limit = 1280;
    float det_thresh = 0.3f, box_thresh = 0.6f, unclip = 1.5f, cascade_thr = 0.5f;
    int rec_engine = FASTOCR_REC_GPU;
    int decoders = 4;
    int cpu_workers = 4;
    bool decode_half = false;
    int rec_h = 48, rec_w = 320, rec_max_w = 8192;

    std::vector<std::string> chars1, chars2;
    std::vector<std::string> ephemeral_mlmodelc;

    // 引擎级互斥锁（P0-1：同一引擎实例同一时刻只处理一个单张或批量调用）
    std::mutex run_mu;
    // 懒加载锁（保护按需编译/载入单个 CoreML 桶及 ephemeral_mlmodelc 记录）
    std::mutex load_mu;

    // 6 个静态 ANE 检测桶（按需懒加载，失败时禁用该桶并自动降级到其他可用桶）
    std::atomic<bool> det_present[kNumDetBuckets];
    std::atomic<bool> det_ready[kNumDetBuckets];
    CoreMLStatic det_models[kNumDetBuckets];
    MLMultiArray* det_in[kNumDetBuckets] = {nullptr};
    std::vector<uint8_t> det_seen;

    // CoreML 识别模型（大桶用于跨图批量，小桶用于单张低延迟；按需懒加载，失败时记忆并降级）
    bool rec_big_present[3] = {false};
    bool rec_small_present[3] = {false};
    std::atomic<bool> rec_ane_big_ready[3], rec_gpu_big_ready[3];
    std::atomic<bool> rec_ane_big_failed[3], rec_gpu_big_failed[3];
    std::atomic<bool> rec_ane_small_ready[3], rec_gpu_small_ready[3];
    std::atomic<bool> rec_ane_small_failed[3], rec_gpu_small_failed[3];
    CoreMLStatic rec_ane_big[3], rec_gpu_big[3];
    CoreMLStatic rec_ane_small[3], rec_gpu_small[3];
    bool coreml_rec_ready = false;
    MLMultiArray* single_ane_big_in[3] = {nullptr};
    MLMultiArray* single_ane_small_in[3] = {nullptr};
    MLMultiArray* single_gpu_big_in[3] = {nullptr};
    MLMultiArray* single_gpu_small_in[3] = {nullptr};

    // Cascade 二阶段 CoreML GPU small_rec 桶（srec_4x320/4x640/2x1280，按需懒加载；缺失/失败时回退 CPU MNN）
    bool srec_s2_present[3] = {false};
    bool has_srec_s2 = false;
    std::atomic<bool> srec_s2_ready[3];
    std::atomic<bool> srec_s2_failed[3];
    CoreMLStatic srec_s2_gpu[3];
    MLMultiArray* srec_s2_in[3] = {nullptr};

    FastOcrEngine() {
        for (int k = 0; k < kNumDetBuckets; k++) {
            det_present[k].store(false, std::memory_order_relaxed);
            det_ready[k].store(false, std::memory_order_relaxed);
        }
        for (int b = 0; b < 3; b++) {
            rec_ane_big_ready[b].store(false, std::memory_order_relaxed);
            rec_gpu_big_ready[b].store(false, std::memory_order_relaxed);
            rec_ane_big_failed[b].store(false, std::memory_order_relaxed);
            rec_gpu_big_failed[b].store(false, std::memory_order_relaxed);
            rec_ane_small_ready[b].store(false, std::memory_order_relaxed);
            rec_gpu_small_ready[b].store(false, std::memory_order_relaxed);
            rec_ane_small_failed[b].store(false, std::memory_order_relaxed);
            rec_gpu_small_failed[b].store(false, std::memory_order_relaxed);
            srec_s2_ready[b].store(false, std::memory_order_relaxed);
            srec_s2_failed[b].store(false, std::memory_order_relaxed);
        }
    }

    bool ensure_srec_s2_loaded(int b) {
        if (srec_s2_failed[b].load(std::memory_order_acquire)) return false;
        if (srec_s2_ready[b].load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(load_mu);
        if (srec_s2_failed[b].load(std::memory_order_relaxed)) return false;
        if (srec_s2_ready[b].load(std::memory_order_relaxed)) return true;
        const RecBucketSpec& spec = kSRecSmall[b];
        @autoreleasepool {
            NSURL* u = ensure_compiled_coreml(coreml_dir + "/" + spec.fname, ephemeral_mlmodelc);
            if (!u || !srec_s2_gpu[b].load(u, MLComputeUnitsCPUAndGPU)) {
                srec_s2_failed[b].store(true, std::memory_order_release);
                return false;
            }
            NSError* err = nil;
            srec_s2_in[b] = [[MLMultiArray alloc]
                initWithShape:@[@(spec.b), @3, @48, @(spec.w)]
                     dataType:MLMultiArrayDataTypeFloat16
                        error:&err];
            if (!srec_s2_in[b] || err) {
                srec_s2_failed[b].store(true, std::memory_order_release);
                return false;
            }
        }
        srec_s2_ready[b].store(true, std::memory_order_release);
        return true;
    }

    struct S2Item {
        const ImageView* img;
        Box box;
        int rw;
        Line* target;
    };

    // Runs CoreML GPU stage-2 batch; returns false without touching MNN if the CoreML bucket cannot load,
    // so callers can route fallback safely (direct MNN in single-image after join, or cpu_q in batch).
    bool run_srec_s2_gpu_batch(int b, const S2Item* items, int take) {
        const int B = kSRecSmall[b].b;
        const int W = kSRecSmall[b].w;
        const size_t one_sz = (size_t)3 * rec_h * W;
        if (!ensure_srec_s2_loaded(b)) {
            return false;
        }
        MLMultiArray* arr = srec_s2_in[b];
        @autoreleasepool {
            [arr getMutableBytesWithHandler:^(void* mutableBytes, NSInteger, NSArray<NSNumber*>* strides) {
                const size_t s0 = (size_t)strides[0].longLongValue;
                const size_t s1 = (size_t)strides[1].longLongValue;
                const size_t s2 = (size_t)strides[2].longLongValue;
                __fp16* dst_all = (__fp16*)mutableBytes;
                if (s2 == (size_t)W && s1 == (size_t)48 * W && s0 == one_sz) {
                    for (int s = 0; s < take; s++) {
                        fused_crop_resize_norm<__fp16>(*items[s].img, items[s].box, rec_h, items[s].rw, W,
                                                       dst_all + (size_t)s * one_sz);
                    }
                    if (take < B) {
                        std::memset(dst_all + (size_t)take * one_sz, 0,
                                    (size_t)(B - take) * one_sz * sizeof(__fp16));
                    }
                } else {
                    std::vector<__fp16> tmp((size_t)B * one_sz, (__fp16)0.0f);
                    for (int s = 0; s < take; s++) {
                        fused_crop_resize_norm<__fp16>(*items[s].img, items[s].box, rec_h, items[s].rw, W,
                                                       tmp.data() + (size_t)s * one_sz);
                    }
                    size_t plane_src = (size_t)48 * W;
                    for (int b_i = 0; b_i < B; b_i++)
                        for (int c = 0; c < 3; c++) {
                            const __fp16* sp = tmp.data() + (size_t)b_i * one_sz + (size_t)c * plane_src;
                            __fp16* dp = dst_all + (size_t)b_i * s0 + (size_t)c * s1;
                            if (s2 == (size_t)W) std::memcpy(dp, sp, plane_src * sizeof(__fp16));
                            else for (int y = 0; y < 48; y++) std::memcpy(dp + (size_t)y * s2, sp + (size_t)y * W, (size_t)W * sizeof(__fp16));
                        }
                }
            }];
        }
        std::vector<std::string> txts;
        std::vector<float> scs, minps;
        run_coreml_rec_batch(srec_s2_gpu[b].model, arr, nullptr, B, W, take, chars2, txts, scs, minps);
        for (int s = 0; s < take; s++) {
            items[s].target->text = std::move(txts[s]);
            items[s].target->score = scs[s];
        }
        return true;
    }

    bool ensure_det_loaded(int k) {
        if (det_ready[k].load(std::memory_order_acquire)) return true;
        if (!det_present[k].load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(load_mu);
        if (det_ready[k].load(std::memory_order_relaxed)) return true;
        if (!det_present[k].load(std::memory_order_relaxed)) return false;
        @autoreleasepool {
            NSURL* u = ensure_compiled_coreml(coreml_dir + "/" + kDetBuckets[k].fname, ephemeral_mlmodelc);
            if (!u || !det_models[k].load(u, MLComputeUnitsCPUAndNeuralEngine)) {
                det_present[k].store(false, std::memory_order_release);
                return false;
            }
            NSError* err = nil;
            det_in[k] = [[MLMultiArray alloc]
                initWithShape:@[@1, @3, @(kDetBuckets[k].h), @(kDetBuckets[k].w)]
                     dataType:MLMultiArrayDataTypeFloat16
                        error:&err];
            if (!det_in[k] || err) {
                det_present[k].store(false, std::memory_order_release);
                return false;
            }
        }
        det_ready[k].store(true, std::memory_order_release);
        return true;
    }

    bool ensure_rec_loaded(int lane, bool is_small, int b, bool need_single_in) {
        std::atomic<bool>& flag = is_small
            ? (lane == 0 ? rec_ane_small_ready[b] : rec_gpu_small_ready[b])
            : (lane == 0 ? rec_ane_big_ready[b]   : rec_gpu_big_ready[b]);
        std::atomic<bool>& failed = is_small
            ? (lane == 0 ? rec_ane_small_failed[b] : rec_gpu_small_failed[b])
            : (lane == 0 ? rec_ane_big_failed[b]   : rec_gpu_big_failed[b]);
        MLMultiArray* __strong& single_arr = is_small
            ? (lane == 0 ? single_ane_small_in[b] : single_gpu_small_in[b])
            : (lane == 0 ? single_ane_big_in[b]   : single_gpu_big_in[b]);
        if (failed.load(std::memory_order_acquire)) return false;
        if (flag.load(std::memory_order_acquire) && (!need_single_in || single_arr != nil)) return true;

        std::lock_guard<std::mutex> lk(load_mu);
        if (failed.load(std::memory_order_relaxed)) return false;
        CoreMLStatic& slot = is_small
            ? (lane == 0 ? rec_ane_small[b] : rec_gpu_small[b])
            : (lane == 0 ? rec_ane_big[b]   : rec_gpu_big[b]);
        const RecBucketSpec& spec = is_small
            ? ((mode == FASTOCR_MODE_ACCURATE) ? kSRecSmall[b] : kRecSmall[b])
            : ((mode == FASTOCR_MODE_ACCURATE) ? kSRecBig[b]   : kRecBig[b]);
        MLComputeUnits cu = (lane == 0) ? MLComputeUnitsCPUAndNeuralEngine : MLComputeUnitsCPUAndGPU;

        @autoreleasepool {
            if (!slot.loaded) {
                NSURL* u = ensure_compiled_coreml(coreml_dir + "/" + spec.fname, ephemeral_mlmodelc);
                if (!u || !slot.load(u, cu)) {
                    failed.store(true, std::memory_order_release);
                    return false;
                }
            }
            if (need_single_in && !single_arr) {
                NSError* err = nil;
                single_arr = [[MLMultiArray alloc]
                    initWithShape:@[@(spec.b), @3, @48, @(spec.w)]
                         dataType:MLMultiArrayDataTypeFloat16
                            error:&err];
                if (!single_arr || err) {
                    failed.store(true, std::memory_order_release);
                    return false;
                }
            }
        }
        flag.store(true, std::memory_order_release);
        return true;
    }

    // 单张与批量统一的车道分配规则（lane 0 = ANE, lane 1 = GPU）
    int line_lane(int line_idx) const {
        if (rec_engine == FASTOCR_REC_ANE) return 0;
        if (rec_engine == FASTOCR_REC_GPU) return 1;
        return line_idx & 1; // FASTOCR_REC_BOTH: 偶数行 ANE，奇数行 GPU
    }

    // MNN 线程池（权重共享）
    MnnNet tiny_root, small_root;
    std::vector<MnnNet> tiny_nets, small_nets;

    ~FastOcrEngine() {
        @autoreleasepool {
            NSFileManager* fm = [NSFileManager defaultManager];
            for (const auto& p : ephemeral_mlmodelc) {
                [fm removeItemAtPath:[NSString stringWithUTF8String:p.c_str()] error:nil];
            }
        }
    }

    int pick_det_bucket_with_limit(int w, int h, int limit, int& rh, int& rw) const {
        double ratio = 1.0;
        if (std::max(h, w) > limit) ratio = (double)limit / std::max(h, w);
        rh = std::max((int)std::nearbyint(h * ratio / 32.0) * 32, 32);
        rw = std::max((int)std::nearbyint(w * ratio / 32.0) * 32, 32);
        int best_k = -1, best_area = 1 << 30;
        for (int k = 0; k < kNumDetBuckets; k++) {
            if (!det_present[k].load(std::memory_order_acquire)) continue;
            if (kDetBuckets[k].h >= rh && kDetBuckets[k].w >= rw) {
                int area = kDetBuckets[k].h * kDetBuckets[k].w;
                if (area < best_area) { best_area = area; best_k = k; }
            }
        }
        if (best_k < 0) {
            for (int k = kNumDetBuckets - 1; k >= 0; k--) {
                if (det_present[k].load(std::memory_order_acquire)) { best_k = k; break; }
            }
            if (best_k < 0) throw std::runtime_error("No detection bucket loaded");
            rh = std::min(rh, kDetBuckets[best_k].h);
            rw = std::min(rw, kDetBuckets[best_k].w);
        }
        return best_k;
    }

    int pick_det_bucket(int w, int h, int& rh, int& rw) const {
        return pick_det_bucket_with_limit(w, h, std::min(det_limit, 1280), rh, rw);
    }

    int pick_and_load_det_bucket_with_limit(int w, int h, int limit, int& rh, int& rw) {
        for (;;) {
            int k = pick_det_bucket_with_limit(w, h, limit, rh, rw);
            if (ensure_det_loaded(k)) return k;
        }
    }

    bool needs_tiling(int w, int h) const {
        int mx = std::max(w, h), mn = std::max(1, std::min(w, h));
        double aspect = (double)mx / (double)mn;
        if (aspect > 2.0 && mx > 1280) return true;
        if (det_limit > 1280 && mx > 1280) return true;
        return false;
    }

    std::vector<Box> run_det_direct(const ImageView& img, int rh, int rw, int k) {
        int pad_h = kDetBuckets[k].h, pad_w = kDetBuckets[k].w;
        [det_in[k] getMutableBytesWithHandler:^(void* mutableBytes, NSInteger, NSArray<NSNumber*>* strides) {
            size_t sc = (size_t)strides[1].longLongValue;
            size_t sh = (size_t)strides[2].longLongValue;
            det_preprocess_to_fp16(img, rw, rh, pad_w, pad_h, (__fp16*)mutableBytes, sc, sh);
        }];
        return run_det_on_loaded_input(img.w, img.h, rh, rw, k);
    }

    std::vector<Box> run_det_from_pre(const ImageView& img, int rh, int rw, int k, const std::vector<__fp16>& fp16_buf) {
        if (!ensure_det_loaded(k)) {
            return detect_image(img);
        }
        int pad_h = kDetBuckets[k].h, pad_w = kDetBuckets[k].w;
        const __fp16* src_p = fp16_buf.data();
        const size_t plane_src = (size_t)pad_h * pad_w;
        [det_in[k] getMutableBytesWithHandler:^(void* mutableBytes, NSInteger, NSArray<NSNumber*>* strides) {
            size_t sc = (size_t)strides[1].longLongValue;
            size_t sh = (size_t)strides[2].longLongValue;
            __fp16* dst = (__fp16*)mutableBytes;
            if (sh == (size_t)pad_w && sc == plane_src) {
                std::memcpy(dst, src_p, 3 * plane_src * sizeof(__fp16));
            } else {
                for (int c = 0; c < 3; c++) {
                    const __fp16* sp = src_p + (size_t)c * plane_src;
                    __fp16* dp = dst + (size_t)c * sc;
                    if (sh == (size_t)pad_w) std::memcpy(dp, sp, plane_src * sizeof(__fp16));
                    else for (int y = 0; y < pad_h; y++) std::memcpy(dp + (size_t)y * sh, sp + (size_t)y * pad_w, (size_t)pad_w * sizeof(__fp16));
                }
            }
        }];
        return run_det_on_loaded_input(img.w, img.h, rh, rw, k);
    }

    std::vector<Box> run_det_on_loaded_input(int w, int h, int rh, int rw, int k) {
        std::vector<Box> boxes;
        @autoreleasepool {
            NSError* err = nil;
            MLDictionaryFeatureProvider* fp = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{@"x": [MLFeatureValue featureValueWithMultiArray:det_in[k]]}
                             error:&err];
            if (!fp || err) {
                throw std::runtime_error(std::string("CoreML det feature provider error: ") +
                                         (err ? err.localizedDescription.UTF8String : "unknown"));
            }
            id<MLFeatureProvider> out = [det_models[k].model predictionFromFeatures:fp error:&err];
            if (!out || err) {
                throw std::runtime_error(std::string("CoreML det prediction failed: ") +
                                         (err ? err.localizedDescription.UTF8String : "unknown"));
            }
            MLMultiArray* oa = [out featureValueForName:@"fetch_name_0"].multiArrayValue;
            if (!oa) throw std::runtime_error("CoreML det output missing fetch_name_0");
            MLMultiArrayDataType dt = oa.dataType;
            size_t stride_h = (size_t)oa.strides[2].longLongValue;
            size_t stride_w = (size_t)oa.strides[3].longLongValue;

            // Zero-copy DB post-processing directly over CoreML output buffer with NEON 8-wide FP16 scan.
            auto run_db = [&](auto get_val, auto skip_8_bg) {
                const size_t plane = (size_t)rh * rw;
                det_seen.assign(plane, 0);
                uint8_t* seen = det_seen.data();
                std::vector<int> stack, rmin, rmax;
                const double ws = (double)w / rw, hs = (double)h / rh;
                for (int y0 = 0; y0 < rh; y0++) {
                    const size_t row_i0 = (size_t)y0 * rw;
                    int x0 = 0;
                    for (; x0 + 8 <= rw; ) {
                        if (skip_8_bg(y0, x0)) { x0 += 8; continue; }
                        int x_end = x0 + 8;
                        for (; x0 < x_end; x0++) {
                            size_t i0 = row_i0 + x0;
                            if (seen[i0] || get_val(y0, x0) <= det_thresh) continue;
                            int ymin = y0;
                            stack.clear(); stack.push_back((int)i0); seen[i0] = 1;
                            rmin.assign(1, x0); rmax.assign(1, x0);
                            while (!stack.empty()) {
                                int i = stack.back(); stack.pop_back();
                                int y = i / rw, xx = i % rw;
                                if ((int)rmin.size() <= y - ymin) { rmin.resize(y - ymin + 1, 1 << 30); rmax.resize(y - ymin + 1, -1); }
                                rmin[y - ymin] = std::min(rmin[y - ymin], xx);
                                rmax[y - ymin] = std::max(rmax[y - ymin], xx);
                                for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                                    int ny = y + dy, nx = xx + dx;
                                    if (ny < ymin || ny >= rh || nx < 0 || nx >= rw) continue;
                                    size_t j = (size_t)ny * rw + nx;
                                    if (!seen[j] && get_val(ny, nx) > det_thresh) { seen[j] = 1; stack.push_back((int)j); }
                                }
                            }
                            std::vector<Pt> pts;
                            pts.reserve(rmin.size() * 2);
                            for (size_t idx = 0; idx < rmin.size(); idx++) if (rmax[idx] >= 0) {
                                pts.push_back({(float)rmin[idx], (float)(ymin + (int)idx)});
                                pts.push_back({(float)rmax[idx], (float)(ymin + (int)idx)});
                            }
                            Pt b[4]; float bw, bh;
                            if (!min_area_rect(pts, b, bw, bh)) continue;
                            if (std::min(bw, bh) < 3) continue;
                            order_box(b);
                            float fx0 = 1e9f, fx1 = -1e9f, fy0 = 1e9f, fy1 = -1e9f;
                            for (auto& q : b) { fx0 = std::min(fx0, q.x); fx1 = std::max(fx1, q.x); fy0 = std::min(fy0, q.y); fy1 = std::max(fy1, q.y); }
                            int xa = std::max(0, std::min((int)std::floor(fx0), rw - 1)), xb = std::max(0, std::min((int)std::ceil(fx1), rw - 1));
                            int ya = std::max(0, std::min((int)std::floor(fy0), rh - 1)), yb = std::max(0, std::min((int)std::ceil(fy1), rh - 1));
                            Pt q[4];
                            for (int m = 0; m < 4; m++) q[m] = {std::floor(b[m].x - xa) + xa, std::floor(b[m].y - ya) + ya};
                            double edx[4], edy[4];
                            for (int m = 0; m < 4; m++) {
                                edx[m] = (double)q[(m + 1) & 3].x - q[m].x;
                                edy[m] = (double)q[(m + 1) & 3].y - q[m].y;
                            }
                            double sum = 0; long cnt = 0;
                            for (int y = ya; y <= yb; y++) {
                                double cr0 = edx[0] * (y - q[0].y) - edy[0] * (xa - q[0].x);
                                double cr1 = edx[1] * (y - q[1].y) - edy[1] * (xa - q[1].x);
                                double cr2 = edx[2] * (y - q[2].y) - edy[2] * (xa - q[2].x);
                                double cr3 = edx[3] * (y - q[3].y) - edy[3] * (xa - q[3].x);
                                for (int xx = xa; xx <= xb; xx++) {
                                    if ((cr0 >= 0 && cr1 >= 0 && cr2 >= 0 && cr3 >= 0) ||
                                        (cr0 <= 0 && cr1 <= 0 && cr2 <= 0 && cr3 <= 0)) {
                                        sum += get_val(y, xx);
                                        cnt++;
                                    }
                                    cr0 -= edy[0]; cr1 -= edy[1]; cr2 -= edy[2]; cr3 -= edy[3];
                                }
                            }
                            if (cnt == 0 || sum / cnt < box_thresh) continue;
                            float wlen = dist(b[0], b[1]), hlen = dist(b[0], b[3]);
                            if (wlen < 1e-6f || hlen < 1e-6f) continue;
                            float d = wlen * hlen * unclip / (2 * (wlen + hlen));
                            if (std::min(wlen, hlen) + 2 * d < 5) continue;
                            Pt u = {(b[1].x - b[0].x) / wlen, (b[1].y - b[0].y) / wlen}, v = {(b[3].x - b[0].x) / hlen, (b[3].y - b[0].y) / hlen};
                            Pt e[4] = {{b[0].x - d * u.x - d * v.x, b[0].y - d * u.y - d * v.y},
                                       {b[1].x + d * u.x - d * v.x, b[1].y + d * u.y - d * v.y},
                                       {b[2].x + d * u.x + d * v.x, b[2].y + d * u.y + d * v.y},
                                       {b[3].x - d * u.x + d * v.x, b[3].y - d * u.y + d * v.y}};
                            order_box(e);
                            Box bx;
                            for (int m = 0; m < 4; m++) {
                                bx.p[m].x = (float)std::max(0.0, std::min(std::nearbyint(e[m].x * ws), (double)w));
                                bx.p[m].y = (float)std::max(0.0, std::min(std::nearbyint(e[m].y * hs), (double)h));
                            }
                            boxes.push_back(bx);
                        }
                    }
                    for (; x0 < rw; x0++) {
                        size_t i0 = row_i0 + x0;
                        if (seen[i0] || get_val(y0, x0) <= det_thresh) continue;
                        int ymin = y0;
                        stack.clear(); stack.push_back((int)i0); seen[i0] = 1;
                        rmin.assign(1, x0); rmax.assign(1, x0);
                        while (!stack.empty()) {
                            int i = stack.back(); stack.pop_back();
                            int y = i / rw, xx = i % rw;
                            if ((int)rmin.size() <= y - ymin) { rmin.resize(y - ymin + 1, 1 << 30); rmax.resize(y - ymin + 1, -1); }
                            rmin[y - ymin] = std::min(rmin[y - ymin], xx);
                            rmax[y - ymin] = std::max(rmax[y - ymin], xx);
                            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                                int ny = y + dy, nx = xx + dx;
                                if (ny < ymin || ny >= rh || nx < 0 || nx >= rw) continue;
                                size_t j = (size_t)ny * rw + nx;
                                if (!seen[j] && get_val(ny, nx) > det_thresh) { seen[j] = 1; stack.push_back((int)j); }
                            }
                        }
                        std::vector<Pt> pts;
                        pts.reserve(rmin.size() * 2);
                        for (size_t idx = 0; idx < rmin.size(); idx++) if (rmax[idx] >= 0) {
                            pts.push_back({(float)rmin[idx], (float)(ymin + (int)idx)});
                            pts.push_back({(float)rmax[idx], (float)(ymin + (int)idx)});
                        }
                        Pt b[4]; float bw, bh;
                        if (!min_area_rect(pts, b, bw, bh)) continue;
                        if (std::min(bw, bh) < 3) continue;
                        order_box(b);
                        float fx0 = 1e9f, fx1 = -1e9f, fy0 = 1e9f, fy1 = -1e9f;
                        for (auto& q : b) { fx0 = std::min(fx0, q.x); fx1 = std::max(fx1, q.x); fy0 = std::min(fy0, q.y); fy1 = std::max(fy1, q.y); }
                        int xa = std::max(0, std::min((int)std::floor(fx0), rw - 1)), xb = std::max(0, std::min((int)std::ceil(fx1), rw - 1));
                        int ya = std::max(0, std::min((int)std::floor(fy0), rh - 1)), yb = std::max(0, std::min((int)std::ceil(fy1), rh - 1));
                        Pt q[4];
                        for (int m = 0; m < 4; m++) q[m] = {std::floor(b[m].x - xa) + xa, std::floor(b[m].y - ya) + ya};
                        double edx[4], edy[4];
                        for (int m = 0; m < 4; m++) {
                            edx[m] = (double)q[(m + 1) & 3].x - q[m].x;
                            edy[m] = (double)q[(m + 1) & 3].y - q[m].y;
                        }
                        double sum = 0; long cnt = 0;
                        for (int y = ya; y <= yb; y++) {
                            double cr0 = edx[0] * (y - q[0].y) - edy[0] * (xa - q[0].x);
                            double cr1 = edx[1] * (y - q[1].y) - edy[1] * (xa - q[1].x);
                            double cr2 = edx[2] * (y - q[2].y) - edy[2] * (xa - q[2].x);
                            double cr3 = edx[3] * (y - q[3].y) - edy[3] * (xa - q[3].x);
                            for (int xx = xa; xx <= xb; xx++) {
                                if ((cr0 >= 0 && cr1 >= 0 && cr2 >= 0 && cr3 >= 0) ||
                                    (cr0 <= 0 && cr1 <= 0 && cr2 <= 0 && cr3 <= 0)) {
                                    sum += get_val(y, xx);
                                    cnt++;
                                }
                                cr0 -= edy[0]; cr1 -= edy[1]; cr2 -= edy[2]; cr3 -= edy[3];
                            }
                        }
                        if (cnt == 0 || sum / cnt < box_thresh) continue;
                        float wlen = dist(b[0], b[1]), hlen = dist(b[0], b[3]);
                        if (wlen < 1e-6f || hlen < 1e-6f) continue;
                        float d = wlen * hlen * unclip / (2 * (wlen + hlen));
                        if (std::min(wlen, hlen) + 2 * d < 5) continue;
                        Pt u = {(b[1].x - b[0].x) / wlen, (b[1].y - b[0].y) / wlen}, v = {(b[3].x - b[0].x) / hlen, (b[3].y - b[0].y) / hlen};
                        Pt e[4] = {{b[0].x - d * u.x - d * v.x, b[0].y - d * u.y - d * v.y},
                                   {b[1].x + d * u.x - d * v.x, b[1].y + d * u.y - d * v.y},
                                   {b[2].x + d * u.x + d * v.x, b[2].y + d * u.y + d * v.y},
                                   {b[3].x - d * u.x + d * v.x, b[3].y - d * u.y + d * v.y}};
                        order_box(e);
                        Box bx;
                        for (int m = 0; m < 4; m++) {
                            bx.p[m].x = (float)std::max(0.0, std::min(std::nearbyint(e[m].x * ws), (double)w));
                            bx.p[m].y = (float)std::max(0.0, std::min(std::nearbyint(e[m].y * hs), (double)h));
                        }
                        boxes.push_back(bx);
                    }
                }
            };

            [oa getBytesWithHandler:^(const void* bytes, NSInteger) {
                if (dt == MLMultiArrayDataTypeFloat16) {
                    const __fp16* op = (const __fp16*)bytes;
                    if (stride_w == 1) {
                        const float16x8_t vth = vdupq_n_f16((__fp16)(det_thresh - 1e-3f));
                        run_db(
                            [&](int y, int x) -> float { return (float)op[(size_t)y * stride_h + x]; },
                            [&](int y, int x) -> bool {
                                float16x8_t v = vld1q_f16((const __fp16*)(op + (size_t)y * stride_h + x));
                                return vmaxvq_u16(vcgtq_f16(v, vth)) == 0;
                            }
                        );
                    } else {
                        run_db(
                            [&](int y, int x) -> float { return (float)op[(size_t)y * stride_h + (size_t)x * stride_w]; },
                            [&](int, int) -> bool { return false; }
                        );
                    }
                } else {
                    const float* op = (const float*)bytes;
                    if (stride_w == 1) {
                        const float32x4_t vth = vdupq_n_f32(det_thresh);
                        run_db(
                            [&](int y, int x) -> float { return op[(size_t)y * stride_h + x]; },
                            [&](int y, int x) -> bool {
                                const float* p = op + (size_t)y * stride_h + x;
                                uint32x4_t m0 = vcgtq_f32(vld1q_f32(p), vth);
                                uint32x4_t m1 = vcgtq_f32(vld1q_f32(p + 4), vth);
                                return vmaxvq_u32(vorrq_u32(m0, m1)) == 0;
                            }
                        );
                    } else {
                        run_db(
                            [&](int y, int x) -> float { return op[(size_t)y * stride_h + (size_t)x * stride_w]; },
                            [&](int, int) -> bool { return false; }
                        );
                    }
                }
            }];
        }
        sort_boxes_reading_order(boxes);
        return boxes;
    }

    // 统一检测入口：普通图直接单桶检测（零拷贝写入 MLMultiArray）；长图或 det_limit > 1280 自动切块 + 去重 + 跨切口合并
    std::vector<Box> detect_image(const ImageView& img) {
        if (!needs_tiling(img.w, img.h)) {
            int rh = 0, rw = 0;
            int k = pick_and_load_det_bucket_with_limit(img.w, img.h, std::min(det_limit, 1280), rh, rw);
            return run_det_direct(img, rh, rw, k);
        }

        // 计算切块方案（最多 64 块）
        const int W = img.w, H = img.h;
        double aspect = (double)std::max(W, H) / (double)std::max(1, std::min(W, H));
        int tile_w = W, tile_h = H, ov_x = 0, ov_y = 0;
        constexpr int kMaxTiles = 64;

        if (aspect > 2.0) {
            if (H >= W) {
                double s = std::min(1.0, 896.0 / (double)W);
                auto compute_h = [&](double sc) {
                    int th = std::max(256, (int)std::floor(1280.0 / sc));
                    int ov = std::max(32, (int)std::floor(160.0 / sc));
                    ov = std::min(ov, th / 3);
                    return std::make_pair(th, ov);
                };
                auto [th, ov] = compute_h(s);
                while (make_axis_tiles(H, th, ov).size() > (size_t)kMaxTiles) {
                    s *= 0.85;
                    std::tie(th, ov) = compute_h(s);
                }
                tile_w = W; ov_x = 0;
                tile_h = th; ov_y = ov;
            } else {
                double s = std::min(1.0, 896.0 / (double)H);
                auto compute_w = [&](double sc) {
                    int tw = std::max(256, (int)std::floor(1280.0 / sc));
                    int ov = std::max(32, (int)std::floor(160.0 / sc));
                    ov = std::min(ov, tw / 3);
                    return std::make_pair(tw, ov);
                };
                auto [tw, ov] = compute_w(s);
                while (make_axis_tiles(W, tw, ov).size() > (size_t)kMaxTiles) {
                    s *= 0.85;
                    std::tie(tw, ov) = compute_w(s);
                }
                tile_h = H; ov_y = 0;
                tile_w = tw; ov_x = ov;
            }
        } else {
            // det_limit > 1280 的大图二维切块
            double s = std::min(1.0, (double)det_limit / (double)std::max(W, H));
            auto compute_2d = [&](double sc) {
                int tl = std::max(256, (int)std::floor(1280.0 / sc));
                int ov = std::max(32, (int)std::floor(160.0 / sc));
                ov = std::min(ov, tl / 3);
                return std::make_pair(tl, ov);
            };
            auto [tl, ov] = compute_2d(s);
            while (make_axis_tiles(W, tl, ov).size() * make_axis_tiles(H, tl, ov).size() > (size_t)kMaxTiles) {
                s *= 0.85;
                std::tie(tl, ov) = compute_2d(s);
            }
            tile_w = tl; tile_h = tl; ov_x = ov; ov_y = ov;
        }

        auto x_tiles = make_axis_tiles(W, tile_w, ov_x);
        auto y_tiles = make_axis_tiles(H, tile_h, ov_y);

        struct TileBox {
            Box box;
            AABB ab;
            int tx_min, tx_max;
            int ty_min, ty_max;
            float cut_margin;
            bool alive = true;
            // Internal tile cuts (image coordinates) this box touches, i.e. where it may be truncated.
            std::vector<float> cut_x, cut_y;
            float cut_tol = 0.f;
        };
        std::vector<TileBox> cands;

        for (int ty = 0; ty < (int)y_tiles.size(); ty++) {
            int y0 = y_tiles[ty].first, th = y_tiles[ty].second;
            for (int tx = 0; tx < (int)x_tiles.size(); tx++) {
                int x0 = x_tiles[tx].first, tw = x_tiles[tx].second;
                ImageView sub = img.subview(x0, y0, tw, th);
                int rh = 0, rw = 0;
                int k = pick_and_load_det_bucket_with_limit(tw, th, 1280, rh, rw);
                auto tboxes = run_det_direct(sub, rh, rw, k);
                for (auto& b : tboxes) {
                    for (int m = 0; m < 4; m++) {
                        b.p[m].x += (float)x0;
                        b.p[m].y += (float)y0;
                    }
                    AABB ab = box_aabb(b);
                    float cx = 0.5f * (ab.x0 + ab.x1);
                    float cy = 0.5f * (ab.y0 + ab.y1);
                    float margin = 1e9f;
                    if (x0 > 0)          margin = std::min(margin, cx - (float)x0);
                    if (x0 + tw < W)     margin = std::min(margin, (float)(x0 + tw) - cx);
                    if (y0 > 0)          margin = std::min(margin, cy - (float)y0);
                    if (y0 + th < H)     margin = std::min(margin, (float)(y0 + th) - cy);
                    cands.push_back({b, ab, tx, tx, ty, ty, margin, true});
                    TileBox& tb = cands.back();
                    // Detector boxes are clamped to the tile, so a box truncated by a cut ends within
                    // ~2 detector pixels of it.
                    tb.cut_tol = 2.5f * std::max((float)tw / (float)std::max(rw, 1), (float)th / (float)std::max(rh, 1)) + 1.0f;
                    if (x0 > 0 && ab.x0 <= (float)x0 + tb.cut_tol) tb.cut_x.push_back((float)x0);
                    if (x0 + tw < W && ab.x1 >= (float)(x0 + tw) - tb.cut_tol) tb.cut_x.push_back((float)(x0 + tw));
                    if (y0 > 0 && ab.y0 <= (float)y0 + tb.cut_tol) tb.cut_y.push_back((float)y0);
                    if (y0 + th < H && ab.y1 >= (float)(y0 + th) - tb.cut_tol) tb.cut_y.push_back((float)(y0 + th));
                }
            }
        }

        auto merge_rotated_boxes = [](const Box& a, const Box& b) -> Box {
            std::vector<Pt> pts;
            pts.reserve(8);
            for (int m = 0; m < 4; m++) pts.push_back(a.p[m]);
            for (int m = 0; m < 4; m++) pts.push_back(b.p[m]);
            Pt r[4];
            float rw_f = 0.f, rh_f = 0.f;
            Box mb;
            if (min_area_rect(pts, r, rw_f, rh_f)) {
                order_box(r);
                for (int m = 0; m < 4; m++) mb.p[m] = r[m];
            } else {
                AABB ma = box_aabb(a), mbb = box_aabb(b);
                float x0 = std::min(ma.x0, mbb.x0), y0 = std::min(ma.y0, mbb.y0);
                float x1 = std::max(ma.x1, mbb.x1), y1 = std::max(ma.y1, mbb.y1);
                mb.p[0] = {x0, y0}; mb.p[1] = {x1, y0}; mb.p[2] = {x1, y1}; mb.p[3] = {x0, y1};
            }
            return mb;
        };

        auto box_geom = [](const Box& b, float& cx, float& cy, float& wlen, float& hlen, float& ux, float& uy, float& ang_deg) {
            cx = 0.25f * (b.p[0].x + b.p[1].x + b.p[2].x + b.p[3].x);
            cy = 0.25f * (b.p[0].y + b.p[1].y + b.p[2].y + b.p[3].y);
            float ex = 0.5f * ((b.p[1].x - b.p[0].x) + (b.p[2].x - b.p[3].x));
            float ey = 0.5f * ((b.p[1].y - b.p[0].y) + (b.p[2].y - b.p[3].y));
            float fx = 0.5f * ((b.p[3].x - b.p[0].x) + (b.p[2].x - b.p[1].x));
            float fy = 0.5f * ((b.p[3].y - b.p[0].y) + (b.p[2].y - b.p[1].y));
            wlen = std::hypot(ex, ey);
            hlen = std::hypot(fx, fy);
            if (wlen >= hlen && wlen > 1e-5f) {
                ux = ex / wlen; uy = ey / wlen;
            } else if (hlen > 1e-5f) {
                ux = fx / hlen; uy = fy / hlen;
            } else {
                ux = 1.f; uy = 0.f;
            }
            if (ux < 0.f || (std::fabs(ux) < 1e-6f && uy < 0.f)) { ux = -ux; uy = -uy; }
            ang_deg = std::atan2(uy, ux) * (180.0f / 3.14159265f);
        };

        auto angle_diff_deg = [](float a, float b) {
            float d = std::fabs(a - b);
            if (d > 90.f) d = 180.f - d;
            return d;
        };

        // M1: 横向切块时，沿倾斜主轴共线合并跨竖直切口的同基线文本行（旋转最小外接矩，不破坏斜体/倾斜行）
        if (x_tiles.size() > 1) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t i = 0; i < cands.size(); i++) {
                    if (!cands[i].alive) continue;
                    for (size_t j = i + 1; j < cands.size(); j++) {
                        if (!cands[j].alive) continue;
                        bool same_single_tile =
                            (cands[i].tx_min == cands[i].tx_max && cands[j].tx_min == cands[j].tx_max &&
                             cands[i].ty_min == cands[i].ty_max && cands[j].ty_min == cands[j].ty_max &&
                             cands[i].tx_min == cands[j].tx_min && cands[i].ty_min == cands[j].ty_min);
                        if (same_single_tile) continue;
                        if (cands[i].tx_min > cands[j].tx_max + 1 || cands[j].tx_min > cands[i].tx_max + 1) continue;
                        if (cands[i].ty_min > cands[j].ty_max + 1 || cands[j].ty_min > cands[i].ty_max + 1) continue;

                        float cxi, cyi, wi, hi, uxi, uyi, angi;
                        float cxj, cyj, wj, hj, uxj, uyj, angj;
                        box_geom(cands[i].box, cxi, cyi, wi, hi, uxi, uyi, angi);
                        box_geom(cands[j].box, cxj, cyj, wj, hj, uxj, uyj, angj);
                        // 跳过竖排文本列（竖排由下方纵向合并处理）
                        if (hi > 1.3f * wi || hj > 1.3f * wj) continue;
                        if (angle_diff_deg(angi, angj) > 15.f) continue;
                        {
                            // Only heal a line that a vertical tile cut actually split: one box must touch
                            // an internal x-cut of its tile that the other box crosses. Without this, two
                            // neighbouring columns on the same baseline (a few px apart) chain-merge.
                            auto crosses_x = [](const AABB& ab, float e, float tol) { return ab.x0 <= e + tol && ab.x1 >= e - tol; };
                            bool linked = false;
                            for (float e : cands[i].cut_x) linked = linked || crosses_x(cands[j].ab, e, cands[i].cut_tol);
                            for (float e : cands[j].cut_x) linked = linked || crosses_x(cands[i].ab, e, cands[j].cut_tol);
                            if (!linked) continue;
                        }

                        if (uxi * uxj + uyi * uyj < 0.f) { uxj = -uxj; uyj = -uyj; }
                        float ux = uxi + uxj, uy = uyi + uyj;
                        float ulen = std::hypot(ux, uy);
                        if (ulen < 1e-5f) continue;
                        ux /= ulen; uy /= ulen;
                        float nx = -uy, ny = ux;

                        float h_avg = 0.5f * (hi + hj);
                        // 沿主轴的法向偏差（共线性判断，避免把上下两行倾斜字误合并）
                        float perp_dist = std::fabs((cxj - cxi) * nx + (cyj - cyi) * ny);
                        if (perp_dist > 0.5f * h_avg) continue;

                        // 沿主轴投影区间判断是否相邻/重叠
                        float umin_i = 1e30f, umax_i = -1e30f, umin_j = 1e30f, umax_j = -1e30f;
                        for (int m = 0; m < 4; m++) {
                            float pi = cands[i].box.p[m].x * ux + cands[i].box.p[m].y * uy;
                            float pj = cands[j].box.p[m].x * ux + cands[j].box.p[m].y * uy;
                            umin_i = std::min(umin_i, pi); umax_i = std::max(umax_i, pi);
                            umin_j = std::min(umin_j, pj); umax_j = std::max(umax_j, pj);
                        }
                        float gap = std::max(umin_i, umin_j) - std::min(umax_i, umax_j);
                        if (gap > 0.5f * h_avg) continue;

                        Box mb = merge_rotated_boxes(cands[i].box, cands[j].box);
                        cands[i].box = mb;
                        cands[i].ab = box_aabb(mb);
                        cands[i].tx_min = std::min(cands[i].tx_min, cands[j].tx_min);
                        cands[i].tx_max = std::max(cands[i].tx_max, cands[j].tx_max);
                        cands[i].ty_min = std::min(cands[i].ty_min, cands[j].ty_min);
                        cands[i].ty_max = std::max(cands[i].ty_max, cands[j].ty_max);
                        cands[i].cut_margin = std::max(cands[i].cut_margin, cands[j].cut_margin);
                        cands[i].cut_x.insert(cands[i].cut_x.end(), cands[j].cut_x.begin(), cands[j].cut_x.end());
                        cands[i].cut_y.insert(cands[i].cut_y.end(), cands[j].cut_y.begin(), cands[j].cut_y.end());
                        cands[i].cut_tol = std::max(cands[i].cut_tol, cands[j].cut_tol);
                        cands[j].alive = false;
                        changed = true;
                    }
                }
            }
        }

        // M2: 纵向切块时，合并跨水平切口被截断的竖排文本列（不触碰横排行）
        if (y_tiles.size() > 1) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t i = 0; i < cands.size(); i++) {
                    if (!cands[i].alive) continue;
                    for (size_t j = i + 1; j < cands.size(); j++) {
                        if (!cands[j].alive) continue;
                        bool same_single_tile =
                            (cands[i].tx_min == cands[i].tx_max && cands[j].tx_min == cands[j].tx_max &&
                             cands[i].ty_min == cands[i].ty_max && cands[j].ty_min == cands[j].ty_max &&
                             cands[i].tx_min == cands[j].tx_min && cands[i].ty_min == cands[j].ty_min);
                        if (same_single_tile) continue;
                        if (cands[i].ty_min > cands[j].ty_max + 1 || cands[j].ty_min > cands[i].ty_max + 1) continue;
                        if (cands[i].tx_min > cands[j].tx_max + 1 || cands[j].tx_min > cands[i].tx_max + 1) continue;

                        float cxi, cyi, wi, hi, uxi, uyi, angi;
                        float cxj, cyj, wj, hj, uxj, uyj, angj;
                        box_geom(cands[i].box, cxi, cyi, wi, hi, uxi, uyi, angi);
                        box_geom(cands[j].box, cxj, cyj, wj, hj, uxj, uyj, angj);
                        // 至少一个是竖排列，且两者都不是横排长行
                        if (!(hi >= 1.3f * wi || hj >= 1.3f * wj)) continue;
                        // Only join pieces of a column that a horizontal cut actually split: one box
                        // must touch an internal y-cut of its tile that the other box crosses. Without
                        // this, single glyphs taller than wide (digits in a receipt column) detected in
                        // the overlap band chain-merge into a fake vertical line.
                        {
                            auto crosses_y = [](const AABB& ab, float e, float tol) { return ab.y0 <= e + tol && ab.y1 >= e - tol; };
                            bool linked = false;
                            for (float e : cands[i].cut_y) linked = linked || crosses_y(cands[j].ab, e, cands[i].cut_tol);
                            for (float e : cands[j].cut_y) linked = linked || crosses_y(cands[i].ab, e, cands[j].cut_tol);
                            if (!linked) continue;
                        }
                        if (wi > 1.2f * hi || wj > 1.2f * hj) continue;
                        if (angle_diff_deg(angi, angj) > 15.f) continue;

                        const AABB& a = cands[i].ab;
                        const AABB& b = cands[j].ab;
                        float x_inter = std::max(0.f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
                        float x_union = std::max(a.x1, b.x1) - std::min(a.x0, b.x0);
                        float x_min_w = std::min(a.w(), b.w());
                        if (x_union <= 1e-5f || (x_inter / x_union <= 0.50f && (x_min_w <= 1e-5f || x_inter / x_min_w <= 0.65f))) continue;

                        float w_avg = 0.5f * (wi + wj);
                        float v_gap = std::max(a.y0, b.y0) - std::min(a.y1, b.y1);
                        if (v_gap > 0.6f * w_avg) continue;

                        Box mb = merge_rotated_boxes(cands[i].box, cands[j].box);
                        cands[i].box = mb;
                        cands[i].ab = box_aabb(mb);
                        cands[i].tx_min = std::min(cands[i].tx_min, cands[j].tx_min);
                        cands[i].tx_max = std::max(cands[i].tx_max, cands[j].tx_max);
                        cands[i].ty_min = std::min(cands[i].ty_min, cands[j].ty_min);
                        cands[i].ty_max = std::max(cands[i].ty_max, cands[j].ty_max);
                        cands[i].cut_margin = std::max(cands[i].cut_margin, cands[j].cut_margin);
                        cands[i].cut_x.insert(cands[i].cut_x.end(), cands[j].cut_x.begin(), cands[j].cut_x.end());
                        cands[i].cut_y.insert(cands[i].cut_y.end(), cands[j].cut_y.begin(), cands[j].cut_y.end());
                        cands[i].cut_tol = std::max(cands[i].cut_tol, cands[j].cut_tol);
                        cands[j].alive = false;
                        changed = true;
                    }
                }
            }
        }

        // 重叠区去重（旋转几何）：只有"同一行"的框才可能互为重复。
        // 轴对齐外接框的 IoU/IoM 对倾斜长行不可靠：2° 倾斜、2400px 长的行外接框会高出好几倍，
        // 相邻两条不同的行会被误判为重复而整行删除。因此这里要求：
        //   1) 主轴夹角 <= 15°，且两框中心沿法向的距离 <= 0.5 * 平均短边（同一行）；
        //   2) 沿主轴的投影区间重叠 >= 较短框长度的 80% -> 视为重复，保留离切口更远的那个；
        //   3) 有重叠但不足 80% -> 同一行的两段残片，合并为一个旋转框，而不是丢掉其中一段。
        {
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t i = 0; i < cands.size(); i++) {
                    if (!cands[i].alive) continue;
                    for (size_t j = i + 1; j < cands.size(); j++) {
                        if (!cands[j].alive) continue;
                        bool same_single_tile =
                            (cands[i].tx_min == cands[i].tx_max && cands[j].tx_min == cands[j].tx_max &&
                             cands[i].ty_min == cands[i].ty_max && cands[j].ty_min == cands[j].ty_max &&
                             cands[i].tx_min == cands[j].tx_min && cands[i].ty_min == cands[j].ty_min);
                        if (same_single_tile) continue;
                        const AABB& a = cands[i].ab;
                        const AABB& b = cands[j].ab;
                        if (std::min(a.x1, b.x1) <= std::max(a.x0, b.x0) ||
                            std::min(a.y1, b.y1) <= std::max(a.y0, b.y0)) continue;

                        // A box truncated by a cut of its own tile that lies mostly inside a box from
                        // another tile is the cut-off copy of that box. Drop it before the same-line test:
                        // a narrow sliver of a word is taller than wide, so its main axis looks vertical
                        // and the angle gate below would otherwise keep it. Also drop a cut sliver whose
                        // adjacent-tile parent strictly straddles that same tile cut on the same line band
                        // and contains the sliver within half a line-height of DB unclip margin (a 2px
                        // protruding glyph stroke unclips into blank margin, so raw area overlap can dip
                        // below 50%).
                        {
                            const bool i_small = quad_area(cands[i].box) <= quad_area(cands[j].box);
                            TileBox& sm = i_small ? cands[i] : cands[j];
                            const TileBox& lg = i_small ? cands[j] : cands[i];
                            if (!sm.cut_x.empty() || !sm.cut_y.empty()) {
                                const float sa = quad_area(sm.box);
                                bool drop_sliver = (sa > 1e-5f && convex_overlap_area(sm.box, lg.box) >= 0.7f * sa);
                                if (!drop_sliver) {
                                    const float y_inter = std::min(sm.ab.y1, lg.ab.y1) - std::max(sm.ab.y0, lg.ab.y0);
                                    const float min_h = std::min(sm.ab.h(), lg.ab.h());
                                    if (min_h > 1e-5f && y_inter >= 0.5f * min_h) {
                                        const float margin = 0.5f * lg.ab.h();
                                        for (float e : sm.cut_x) {
                                            if (lg.ab.x0 < e && lg.ab.x1 > e &&
                                                sm.ab.x0 >= lg.ab.x0 - margin && sm.ab.x1 <= lg.ab.x1 + margin) {
                                                drop_sliver = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (!drop_sliver) {
                                    const float x_inter = std::min(sm.ab.x1, lg.ab.x1) - std::max(sm.ab.x0, lg.ab.x0);
                                    const float min_w = std::min(sm.ab.w(), lg.ab.w());
                                    if (min_w > 1e-5f && x_inter >= 0.5f * min_w) {
                                        const float margin = 0.5f * lg.ab.w();
                                        for (float e : sm.cut_y) {
                                            if (lg.ab.y0 < e && lg.ab.y1 > e &&
                                                sm.ab.y0 >= lg.ab.y0 - margin && sm.ab.y1 <= lg.ab.y1 + margin) {
                                                drop_sliver = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (drop_sliver) {
                                    sm.alive = false;
                                    changed = true;
                                    if (i_small) break;
                                    continue;
                                }
                            }
                        }

                        // Near-square boxes have no reliable main axis (w vs h decides 0 or 90 deg), so the
                        // angle gate below would keep both copies of a single glyph. A box lying >= 80% inside a
                        // box from another tile is the same text: drop the fragment / the copy nearer a cut.
                        {
                            const float qa = quad_area(cands[i].box), qb = quad_area(cands[j].box);
                            const float sm_a = std::min(qa, qb);
                            if (sm_a > 1e-5f && convex_overlap_area(cands[i].box, cands[j].box) >= 0.8f * sm_a) {
                                bool keep_i;
                                if (std::max(qa, qb) > 1.5f * sm_a) keep_i = qa > qb;  // fragment inside a longer line
                                else keep_i = (cands[i].cut_margin > cands[j].cut_margin + 1e-3f) ||
                                              (std::fabs(cands[i].cut_margin - cands[j].cut_margin) <= 1e-3f && qa >= qb);
                                changed = true;
                                if (keep_i) { cands[j].alive = false; continue; }
                                cands[i].alive = false;
                                break;
                            }
                        }
                        float cxi, cyi, wi, hi, uxi, uyi, angi;
                        float cxj, cyj, wj, hj, uxj, uyj, angj;
                        box_geom(cands[i].box, cxi, cyi, wi, hi, uxi, uyi, angi);
                        box_geom(cands[j].box, cxj, cyj, wj, hj, uxj, uyj, angj);
                        if (angle_diff_deg(angi, angj) > 15.f) continue;

                        if (uxi * uxj + uyi * uyj < 0.f) { uxj = -uxj; uyj = -uyj; }
                        float ux = uxi + uxj, uy = uyi + uyj;
                        float ulen = std::hypot(ux, uy);
                        if (ulen < 1e-5f) continue;
                        ux /= ulen; uy /= ulen;
                        float nx = -uy, ny = ux;
                        float short_avg = 0.5f * (std::min(wi, hi) + std::min(wj, hj));
                        float perp_dist = std::fabs((cxj - cxi) * nx + (cyj - cyi) * ny);
                        if (perp_dist > 0.5f * short_avg) continue;

                        float umin_i = 1e30f, umax_i = -1e30f, umin_j = 1e30f, umax_j = -1e30f;
                        for (int m = 0; m < 4; m++) {
                            float pi = cands[i].box.p[m].x * ux + cands[i].box.p[m].y * uy;
                            float pj = cands[j].box.p[m].x * ux + cands[j].box.p[m].y * uy;
                            umin_i = std::min(umin_i, pi); umax_i = std::max(umax_i, pi);
                            umin_j = std::min(umin_j, pj); umax_j = std::max(umax_j, pj);
                        }
                        float inter = std::min(umax_i, umax_j) - std::max(umin_i, umin_j);
                        if (inter <= 0.f) continue;
                        float shorter = std::min(umax_i - umin_i, umax_j - umin_j);
                        if (shorter <= 1e-5f) continue;

                        if (inter / shorter >= 0.8f) {
                            float aa = a.area(), ba = b.area();
                            const float len_i = umax_i - umin_i, len_j = umax_j - umin_j;
                            bool keep_i;
                            if (inter / std::max(len_i, len_j) < 0.8f) {
                                // The shorter box is a piece of the longer one; dropping the longer box
                                // would lose the text it has beyond the shorter one.
                                keep_i = len_i >= len_j;
                            } else {
                                keep_i = (cands[i].cut_margin > cands[j].cut_margin + 1e-3f) ||
                                         (std::fabs(cands[i].cut_margin - cands[j].cut_margin) <= 1e-3f && aa >= ba);
                            }
                            if (keep_i) {
                                cands[j].alive = false;
                            } else {
                                cands[i].alive = false;
                                changed = true;
                                break;
                            }
                        } else {
                            // Only join two partial copies when a tile cut split them; otherwise they are distinct
                            // neighbours whose boxes touch (e.g. stacked single digits in a receipt column).
                            auto crosses = [](const AABB& ab, float e, float tol, bool xaxis) {
                                return xaxis ? (ab.x0 <= e + tol && ab.x1 >= e - tol) : (ab.y0 <= e + tol && ab.y1 >= e - tol);
                            };
                            bool linked = false;
                            for (float e : cands[i].cut_x) linked = linked || crosses(cands[j].ab, e, cands[i].cut_tol, true);
                            for (float e : cands[j].cut_x) linked = linked || crosses(cands[i].ab, e, cands[j].cut_tol, true);
                            for (float e : cands[i].cut_y) linked = linked || crosses(cands[j].ab, e, cands[i].cut_tol, false);
                            for (float e : cands[j].cut_y) linked = linked || crosses(cands[i].ab, e, cands[j].cut_tol, false);
                            if (!linked) continue;
                            Box mb = merge_rotated_boxes(cands[i].box, cands[j].box);
                            cands[i].box = mb;
                            cands[i].ab = box_aabb(mb);
                            cands[i].tx_min = std::min(cands[i].tx_min, cands[j].tx_min);
                            cands[i].tx_max = std::max(cands[i].tx_max, cands[j].tx_max);
                            cands[i].ty_min = std::min(cands[i].ty_min, cands[j].ty_min);
                            cands[i].ty_max = std::max(cands[i].ty_max, cands[j].ty_max);
                            cands[i].cut_margin = std::max(cands[i].cut_margin, cands[j].cut_margin);
                            cands[i].cut_x.insert(cands[i].cut_x.end(), cands[j].cut_x.begin(), cands[j].cut_x.end());
                            cands[i].cut_y.insert(cands[i].cut_y.end(), cands[j].cut_y.begin(), cands[j].cut_y.end());
                            cands[i].cut_tol = std::max(cands[i].cut_tol, cands[j].cut_tol);
                            cands[j].alive = false;
                        }
                        changed = true;
                    }
                }
            }
        }

        std::vector<Box> out;
        out.reserve(cands.size());
        for (const auto& c : cands) {
            if (c.alive) out.push_back(c.box);
        }
        sort_boxes_reading_order(out);
        return out;
    }

    // 单张低延迟推理（支持 use_det / use_rec，确定性分车道，不改动调用线程 QoS）
    FastOcrResult* run_single_image(const ImageView& img, bool use_det = true, bool use_rec = true) {
        double t0 = now_ms();
        if (!use_det && !use_rec) {
            return pack_result({}, 0.0, 0.0, now_ms() - t0);
        }

        std::vector<Box> boxes;
        if (use_det) {
            boxes = detect_image(img);
        } else {
            Box whole;
            whole.p[0] = {0.f, 0.f};
            whole.p[1] = {(float)img.w, 0.f};
            whole.p[2] = {(float)img.w, (float)img.h};
            whole.p[3] = {0.f, (float)img.h};
            boxes.push_back(whole);
        }
        double t1 = now_ms();

        std::vector<Line> lines(boxes.size());
        for (size_t i = 0; i < boxes.size(); i++) lines[i].box = boxes[i];

        auto finalize_lines = [](std::vector<Line>& lns, float sx, float sy, bool drop_empty_text) {
            if (drop_empty_text) {
                lns.erase(std::remove_if(lns.begin(), lns.end(),
                                         [](const Line& l) { return l.text.empty(); }),
                          lns.end());
            }
            if (sx != 1.0f || sy != 1.0f) {
                for (auto& l : lns) {
                    for (int m = 0; m < 4; m++) {
                        l.box.p[m].x = std::nearbyintf(l.box.p[m].x * sx);
                        l.box.p[m].y = std::nearbyintf(l.box.p[m].y * sy);
                    }
                }
            }
        };

        if (!use_rec || boxes.empty()) {
            finalize_lines(lines, img.coord_sx, img.coord_sy, false);
            double t2 = now_ms();
            return pack_result(lines, t1 - t0, 0.0, t2 - t0);
        }

        std::exception_ptr first_exc = nullptr;
        std::mutex exc_mu;
        auto record_exc = [&](std::exception_ptr ep) {
            std::lock_guard<std::mutex> lk(exc_mu);
            if (!first_exc) first_exc = ep;
        };

        if (mode == FASTOCR_MODE_ACCURATE && !coreml_rec_ready) {
            std::atomic<size_t> cursor{0};
            int nw = std::max(1, (int)small_nets.size());
            ThreadGroup th;
            for (int w = 0; w < nw; w++) {
                th.emplace_back([&, w] {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    try {
                        for (;;) {
                            size_t i = cursor.fetch_add(1);
                            if (i >= boxes.size()) break;
                            float minp = 0.f;
                            run_mnn_rec_line(img, boxes[i], small_nets[w], rec_h, rec_w, rec_max_w,
                                             chars2, lines[i].text, lines[i].score, minp);
                        }
                    } catch (...) { record_exc(std::current_exception()); }
                });
            }
            th.join_all();
            if (first_exc) std::rethrow_exception(first_exc);
        } else {
            const auto& active_chars = (mode == FASTOCR_MODE_ACCURATE) ? chars2 : chars1;
            struct LM { int idx; int rw; };
            std::vector<LM> buckets[2][3]; // [lane: 0=ANE, 1=GPU][width_bucket]
            std::vector<int> overflow;
            for (int i = 0; i < (int)boxes.size(); i++) {
                float cw = std::max(dist(boxes[i].p[0], boxes[i].p[1]), dist(boxes[i].p[2], boxes[i].p[3]));
                float ch = std::max(dist(boxes[i].p[0], boxes[i].p[3]), dist(boxes[i].p[1], boxes[i].p[2]));
                if (cw < 1.f || ch < 1.f) continue;
                double ratio = (ch / cw >= 1.5f) ? (double)ch / cw : (double)cw / ch;
                int lrw = std::max(1, std::min(rec_max_w, (int)std::ceil(rec_h * ratio)));
                int bid = (lrw <= 320) ? 0 : (lrw <= 640 ? 1 : (lrw <= 1280 ? 2 : -1));
                if (bid >= 0) {
                    int lane = line_lane(i);
                    buckets[lane][bid].push_back({i, lrw});
                } else {
                    overflow.push_back(i);
                }
            }

            struct SingleBatch {
                int b;
                bool use_small;
                int B, W, take;
                std::vector<int> line_idxs;
                std::vector<int> rws;
            };
            std::vector<SingleBatch> lane_jobs[2];
            for (int lane = 0; lane < 2; lane++) {
                for (int b = 0; b < 3; b++) {
                    auto& vec = buckets[lane][b];
                    size_t pos = 0;
                    const int W = kRecBig[b].w;
                    const int bigB = kRecBig[b].b;
                    const int smallB = kRecSmall[b].b;
                    while (pos < vec.size()) {
                        int rem = (int)(vec.size() - pos);
                        bool sml_failed = (lane == 0 ? rec_ane_small_failed[b] : rec_gpu_small_failed[b]).load(std::memory_order_acquire);
                        bool use_small = (rem <= smallB && rec_small_present[b] && !sml_failed);
                        int B = use_small ? smallB : bigB;
                        int take = std::min(rem, B);
                        SingleBatch sb;
                        sb.b = b; sb.use_small = use_small; sb.B = B; sb.W = W; sb.take = take;
                        sb.line_idxs.resize(take);
                        sb.rws.resize(take);
                        for (int s = 0; s < take; s++) {
                            sb.line_idxs[s] = vec[pos + s].idx;
                            sb.rws[s] = vec[pos + s].rw;
                        }
                        lane_jobs[lane].push_back(std::move(sb));
                        pos += take;
                    }
                }
            }

            // Cascade stage-2: when CoreML srec small buckets are available (and GPU is allowed),
            // collect <=1280px low-confidence lines and batch them on CoreML GPU, keeping MNN CPU
            // workers for >1280px overflow, rec_engine="ane", or corrupt/missing srec fallback.
            const bool run_s2 = (mode == FASTOCR_MODE_CASCADE && !small_nets.empty());
            const bool use_gpu_s2 = (run_s2 && has_srec_s2);
            std::mutex s2_gpu_mu;
            std::vector<int> s2_gpu_list;
            std::mutex fallback_mu;
            std::vector<int> rec_fallback_lines;
            BoundedQueue<int> s2_q(256);
            ThreadGroup s2_th;
            ScopeExit s2_close_guard{[&] { s2_q.close(); }};
            if (run_s2 && !use_gpu_s2) {
                int nw = std::max(1, (int)small_nets.size());
                for (int w = 0; w < nw; w++) {
                    s2_th.emplace_back([&, w] {
                        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
                        try {
                            int li = -1;
                            while (s2_q.pop(li)) {
                                float minp = 0.f;
                                run_mnn_rec_line(img, boxes[li], small_nets[w], rec_h, rec_w, rec_max_w,
                                                 chars2, lines[li].text, lines[li].score, minp);
                            }
                        } catch (...) { record_exc(std::current_exception()); }
                    });
                }
            }
            auto enqueue_s2 = [&](int li) {
                if (!run_s2) return;
                if (use_gpu_s2) {
                    std::lock_guard<std::mutex> slk(s2_gpu_mu);
                    s2_gpu_list.push_back(li);
                } else {
                    s2_q.push(li);
                }
            };

            ThreadGuard ov_thread;
            if (!overflow.empty()) {
                ov_thread = ThreadGuard(std::thread([&] {
                    try {
                        auto& nets = (mode == FASTOCR_MODE_ACCURATE) ? small_nets : tiny_nets;
                        if (nets.empty()) throw std::runtime_error("MNN fallback model not loaded for >1280px line");
                        std::atomic<size_t> oc{0};
                        int nw = std::min((int)nets.size(), (int)overflow.size());
                        ThreadGroup oth;
                        for (int w = 0; w < nw; w++) {
                            oth.emplace_back([&, w] {
                                try {
                                    for (;;) {
                                        size_t j = oc.fetch_add(1);
                                        if (j >= overflow.size()) break;
                                        int li = overflow[j];
                                        float minp = 0.f;
                                        run_mnn_rec_line(img, boxes[li], nets[w], rec_h, rec_w, rec_max_w,
                                                         active_chars, lines[li].text, lines[li].score, minp);
                                        if (run_s2 && minp < cascade_thr) {
                                            if (use_gpu_s2) {
                                                float minp2 = 0.f;
                                                run_mnn_rec_line(img, boxes[li], small_nets[w % small_nets.size()], rec_h, rec_w, rec_max_w,
                                                                 chars2, lines[li].text, lines[li].score, minp2);
                                            } else {
                                                s2_q.push(li);
                                            }
                                        }
                                    }
                                } catch (...) { record_exc(std::current_exception()); }
                            });
                        }
                        oth.join_all();
                    } catch (...) { record_exc(std::current_exception()); }
                }));
            }

            auto run_lane_jobs = [&](int lane, bool set_qos) {
                if (set_qos) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                try {
                    CoreMLStatic* big_models = (lane == 0) ? rec_ane_big : rec_gpu_big;
                    CoreMLStatic* sml_models = (lane == 0) ? rec_ane_small : rec_gpu_small;
                    for (auto& jb : lane_jobs[lane]) {
                        bool use_sml = jb.use_small && ensure_rec_loaded(lane, true, jb.b, true);
                        int eff_B = jb.B;
                        if (!use_sml) {
                            if (!ensure_rec_loaded(lane, false, jb.b, true)) {
                                std::lock_guard<std::mutex> flk(fallback_mu);
                                for (int s = 0; s < jb.take; s++) rec_fallback_lines.push_back(jb.line_idxs[s]);
                                continue;
                            }
                            eff_B = kRecBig[jb.b].b;
                        }
                        MLModel* mdl = use_sml ? sml_models[jb.b].model : big_models[jb.b].model;
                        MLMultiArray* arr = use_sml
                            ? (lane == 0 ? single_ane_small_in[jb.b] : single_gpu_small_in[jb.b])
                            : (lane == 0 ? single_ane_big_in[jb.b]   : single_gpu_big_in[jb.b]);
                        const int W = jb.W;
                        const size_t one_sz = (size_t)3 * rec_h * W;
                        // Zero-copy crop directly into the MLMultiArray backing store
                        @autoreleasepool {
                            [arr getMutableBytesWithHandler:^(void* mutableBytes, NSInteger, NSArray<NSNumber*>* strides) {
                                const size_t s0 = (size_t)strides[0].longLongValue;
                                const size_t s1 = (size_t)strides[1].longLongValue;
                                const size_t s2 = (size_t)strides[2].longLongValue;
                                __fp16* dst_all = (__fp16*)mutableBytes;
                                if (s2 == (size_t)W && s1 == (size_t)48 * W && s0 == one_sz) {
                                    for (int s = 0; s < jb.take; s++) {
                                        fused_crop_resize_norm<__fp16>(img, boxes[jb.line_idxs[s]], rec_h, jb.rws[s], W,
                                                                       dst_all + (size_t)s * one_sz);
                                    }
                                    if (jb.take < eff_B) {
                                        std::memset(dst_all + (size_t)jb.take * one_sz, 0,
                                                    (size_t)(eff_B - jb.take) * one_sz * sizeof(__fp16));
                                    }
                                } else {
                                    std::vector<__fp16> tmp((size_t)eff_B * one_sz, (__fp16)0.0f);
                                    for (int s = 0; s < jb.take; s++) {
                                        fused_crop_resize_norm<__fp16>(img, boxes[jb.line_idxs[s]], rec_h, jb.rws[s], W,
                                                                       tmp.data() + (size_t)s * one_sz);
                                    }
                                    size_t plane_src = (size_t)48 * W;
                                    for (int b_i = 0; b_i < eff_B; b_i++)
                                        for (int c = 0; c < 3; c++) {
                                            const __fp16* sp = tmp.data() + (size_t)b_i * one_sz + (size_t)c * plane_src;
                                            __fp16* dp = dst_all + (size_t)b_i * s0 + (size_t)c * s1;
                                            if (s2 == (size_t)W) std::memcpy(dp, sp, plane_src * sizeof(__fp16));
                                            else for (int y = 0; y < 48; y++) std::memcpy(dp + (size_t)y * s2, sp + (size_t)y * W, (size_t)W * sizeof(__fp16));
                                        }
                                }
                            }];
                        }
                        std::vector<std::string> txts;
                        std::vector<float> scs, minps;
                        run_coreml_rec_batch(mdl, arr, nullptr, eff_B, W, jb.take, active_chars, txts, scs, minps);
                        for (int s = 0; s < jb.take; s++) {
                            int li = jb.line_idxs[s];
                            lines[li].text = std::move(txts[s]);
                            lines[li].score = scs[s];
                            if (run_s2 && minps[s] < cascade_thr) enqueue_s2(li);
                        }
                    }
                } catch (...) { record_exc(std::current_exception()); }
            };

            if (!lane_jobs[0].empty() && !lane_jobs[1].empty()) {
                ThreadGuard ane_th(std::thread([&] { run_lane_jobs(0, true); }));
                ThreadGuard gpu_th(std::thread([&] { run_lane_jobs(1, true); }));
                ane_th.join();
                gpu_th.join();
            } else if (!lane_jobs[0].empty()) {
                run_lane_jobs(0, false);
            } else if (!lane_jobs[1].empty()) {
                run_lane_jobs(1, false);
            }

            ov_thread.join();
            s2_q.close();
            s2_th.join_all();
            if (first_exc) std::rethrow_exception(first_exc);

            // Graceful MNN fallback for any CoreML rec bucket that failed to compile/load at runtime.
            if (!rec_fallback_lines.empty()) {
                auto& nets = (mode == FASTOCR_MODE_ACCURATE) ? small_nets : tiny_nets;
                if (nets.empty()) throw std::runtime_error("CoreML recognition bucket failed and no MNN fallback is available");
                std::atomic<size_t> fc{0};
                int nw = std::min((int)nets.size(), (int)rec_fallback_lines.size());
                ThreadGroup fth;
                for (int w = 0; w < nw; w++) {
                    fth.emplace_back([&, w] {
                        try {
                            for (;;) {
                                size_t j = fc.fetch_add(1);
                                if (j >= rec_fallback_lines.size()) break;
                                int li = rec_fallback_lines[j];
                                float minp = 0.f;
                                run_mnn_rec_line(img, boxes[li], nets[w], rec_h, rec_w, rec_max_w,
                                                 active_chars, lines[li].text, lines[li].score, minp);
                                if (run_s2 && minp < cascade_thr) {
                                    if (use_gpu_s2) {
                                        std::lock_guard<std::mutex> slk(s2_gpu_mu);
                                        s2_gpu_list.push_back(li);
                                    } else {
                                        float minp2 = 0.f;
                                        run_mnn_rec_line(img, boxes[li], small_nets[w % small_nets.size()], rec_h, rec_w, rec_max_w,
                                                         chars2, lines[li].text, lines[li].score, minp2);
                                    }
                                }
                            }
                        } catch (...) { record_exc(std::current_exception()); }
                    });
                }
                fth.join_all();
                if (first_exc) std::rethrow_exception(first_exc);
            }

            if (use_gpu_s2 && !s2_gpu_list.empty()) {
                std::sort(s2_gpu_list.begin(), s2_gpu_list.end());
                std::vector<S2Item> s2_buckets[3];
                for (int li : s2_gpu_list) {
                    float cw = std::max(dist(boxes[li].p[0], boxes[li].p[1]), dist(boxes[li].p[2], boxes[li].p[3]));
                    float ch = std::max(dist(boxes[li].p[0], boxes[li].p[3]), dist(boxes[li].p[1], boxes[li].p[2]));
                    double ratio = (ch / cw >= 1.5f) ? (double)ch / cw : (double)cw / ch;
                    int lrw = std::max(1, std::min(1280, (int)std::ceil(rec_h * ratio)));
                    int bid = (lrw <= 320) ? 0 : (lrw <= 640 ? 1 : 2);
                    s2_buckets[bid].push_back({&img, boxes[li], lrw, &lines[li]});
                }
                for (int b = 0; b < 3; b++) {
                    const auto& vec = s2_buckets[b];
                    int B = kSRecSmall[b].b;
                    for (size_t pos = 0; pos < vec.size(); pos += (size_t)B) {
                        int take = (int)std::min((size_t)B, vec.size() - pos);
                        if (!run_srec_s2_gpu_batch(b, vec.data() + pos, take)) {
                            // Safe: ov_thread, s2_th, and fth have all joined; this thread owns small_nets[0].
                            for (int s = 0; s < take; s++) {
                                float minp = 0.f;
                                const auto& item = vec[pos + s];
                                run_mnn_rec_line(*item.img, item.box, small_nets[0], rec_h, rec_w, rec_max_w,
                                                 chars2, item.target->text, item.target->score, minp);
                            }
                        }
                    }
                }
            }
        }
        finalize_lines(lines, img.coord_sx, img.coord_sy, use_det && use_rec);
        double t2 = now_ms();
        return pack_result(lines, t1 - t0, t2 - t1, t2 - t0);
    }

    // 批量流式三引擎异构管线（确定性分车道 + 每项错误状态上报）
    FastOcrBatchResult* run_batch_generic(
        int count,
        std::function<std::shared_ptr<ImageView>(int, std::string&)> fetch_img) {
        double t_all0 = now_ms();
        std::vector<std::vector<Line>> all_lines((size_t)count);
        std::vector<std::pair<float, float>> item_scales((size_t)count, {1.0f, 1.0f});
        std::vector<std::string> item_errors((size_t)count);
        std::mutex err_mu;
        auto set_item_err = [&](int fi, const std::string& msg) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (fi >= 0 && fi < count && item_errors[fi].empty()) item_errors[fi] = msg;
        };
        // An exception in a stage that is not tied to one item (dispatch, packing, the closers)
        // fails the whole batch: lines may be lost, so no item can be reported as complete.
        std::string fatal_err;
        auto set_fatal = [&](const char* what) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (fatal_err.empty()) fatal_err = what ? what : "Unknown batch pipeline error";
        };

        struct DecItem {
            int fi;
            std::shared_ptr<ImageView> img;
            bool tiled = false;
            int rh = 0, rw = 0, k = 0;
            std::vector<__fp16> det_fp16;
        };
        struct DetItem { int fi; std::shared_ptr<ImageView> img; std::vector<Box> boxes; };
        struct LineRef { int fi; int li; int rw; std::shared_ptr<ImageView> img; Box box; };
        struct FullBatchTask {
            int bid, B, W, valid_n;
            std::vector<LineRef> items;
            std::vector<__fp16> tensor_data;
        };
        struct CpuRecTask { int fi; int li; std::shared_ptr<ImageView> img; Box box; bool stage1_tiny; };
        struct S2GpuTask { int fi; int li; int rw; int bid; std::shared_ptr<ImageView> img; Box box; };

        BoundedQueue<DecItem> dec_q(4);
        BoundedQueue<DetItem> det_q(4);
        BoundedQueue<std::unique_ptr<FullBatchTask>> batch_q_ane(8);
        BoundedQueue<std::unique_ptr<FullBatchTask>> batch_q_gpu(8);
        BoundedQueue<CpuRecTask> cpu_q(256);
        BoundedQueue<S2GpuTask> s2_gpu_q(256);

        // Stage 0: 多线程解码 + 普通图预缩放（所有线程均由 RAII 守卫管理，异常展开先关队列再 join）
        std::atomic<int> next_fi{0};
        ThreadGroup dec_th;
        ThreadGuard dec_closer;
        ThreadGuard det_th;
        ThreadGuard dispatch_th;
        ThreadGroup workers;
        ThreadGuard pack_th;
        ThreadGroup rec_th;
        ThreadGuard s2_gpu_th;
        ThreadGuard rec_closer;
        ThreadGroup cpu_th;
        ScopeExit close_queues_guard{[&] {
            dec_q.close();
            det_q.close();
            batch_q_ane.close();
            batch_q_gpu.close();
            s2_gpu_q.close();
            cpu_q.close();
        }};

        const int n_decoders = std::max(1, std::min(decoders, count));
        for (int k = 0; k < n_decoders; k++) {
            dec_th.emplace_back([&] {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
                for (;;) {
                    int fi = next_fi.fetch_add(1);
                    if (fi >= count) break;
                    try {
                        std::string err;
                        auto img = fetch_img(fi, err);
                        if (!img || img->w <= 0 || img->h <= 0) {
                            set_item_err(fi, err.empty() ? "Failed to decode image" : err);
                            continue;
                        }
                        if (!validate_dims(img->w, img->h, err)) {
                            set_item_err(fi, err);
                            continue;
                        }
                        item_scales[fi] = {img->coord_sx, img->coord_sy};
                        if (needs_tiling(img->w, img->h)) {
                            dec_q.push({fi, std::move(img), true, 0, 0, 0, {}});
                        } else {
                            int rh = 0, rw = 0;
                            int bk = pick_det_bucket(img->w, img->h, rh, rw);
                            int pad_h = kDetBuckets[bk].h, pad_w = kDetBuckets[bk].w;
                            std::vector<__fp16> det_fp16((size_t)3 * pad_h * pad_w);
                            det_preprocess_to_fp16(*img, rw, rh, pad_w, pad_h, det_fp16.data(), (size_t)pad_h * pad_w, (size_t)pad_w, false);
                            dec_q.push({fi, std::move(img), false, rh, rw, bk, std::move(det_fp16)});
                        }
                    } catch (const std::exception& e) {
                        set_item_err(fi, e.what());
                    } catch (...) {
                        set_item_err(fi, "Unknown decode error");
                    }
                }
            });
        }
        dec_closer = ThreadGuard(std::thread([&] {
            try { dec_th.join_all(); } catch (const std::exception& e) { set_fatal(e.what()); } catch (...) { set_fatal(nullptr); }
            dec_q.close();
        }));

        // Stage 1: ANE 静态检测（普通图直接前向，长图走 detect_image 切块）
        det_th = ThreadGuard(std::thread([&] {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            DecItem it;
            while (dec_q.pop(it)) {
                try {
                    auto boxes = it.tiled ? detect_image(*it.img)
                                          : run_det_from_pre(*it.img, it.rh, it.rw, it.k, it.det_fp16);
                    all_lines[it.fi].resize(boxes.size());
                    for (size_t i = 0; i < boxes.size(); i++) all_lines[it.fi][i].box = boxes[i];
                    det_q.push({it.fi, std::move(it.img), std::move(boxes)});
                } catch (const std::exception& e) {
                    set_item_err(it.fi, e.what());
                } catch (...) {
                    set_item_err(it.fi, "Unknown detection error");
                }
            }
            det_q.close();
        }));

        if (mode == FASTOCR_MODE_ACCURATE && !coreml_rec_ready) {
            dispatch_th = ThreadGuard(std::thread([&] {
                try {
                    DetItem it;
                    while (det_q.pop(it)) {
                        for (int i = 0; i < (int)it.boxes.size(); i++) {
                            cpu_q.push({it.fi, i, it.img, it.boxes[i], false});
                        }
                    }
                } catch (const std::exception& e) {
                    set_fatal(e.what());
                    det_q.close();  // unblock the detection stage, which would wait on a full queue
                } catch (...) {
                    set_fatal(nullptr);
                    det_q.close();
                }
                cpu_q.close();
            }));
            for (int w = 0; w < (int)small_nets.size(); w++) {
                workers.emplace_back([&, w] {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    CpuRecTask tk;
                    while (cpu_q.pop(tk)) {
                        try {
                            float minp = 0.f;
                            Line& ln = all_lines[tk.fi][tk.li];
                            run_mnn_rec_line(*tk.img, tk.box, small_nets[w], rec_h, rec_w, rec_max_w,
                                             chars2, ln.text, ln.score, minp);
                        } catch (const std::exception& e) {
                            set_item_err(tk.fi, e.what());
                        } catch (...) {
                            set_item_err(tk.fi, "Unknown MNN rec error");
                        }
                    }
                });
            }
            dec_closer.join(); det_th.join(); dispatch_th.join();
            workers.join_all();
        } else {
            const auto& active_chars = (mode == FASTOCR_MODE_ACCURATE) ? chars2 : chars1;
            const bool use_ane = (rec_engine == FASTOCR_REC_ANE || rec_engine == FASTOCR_REC_BOTH);
            const bool use_gpu = (rec_engine == FASTOCR_REC_GPU || rec_engine == FASTOCR_REC_BOTH);

            // Stage 2: 与单张入口完全一致的 line_lane(i) 分车道打包（lane 0 = ANE, lane 1 = GPU）
            pack_th = ThreadGuard(std::thread([&] {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                try {
                std::vector<LineRef> pool[2][3];
                auto emit = [&](int lane, int bid) {
                    if (pool[lane][bid].empty()) return;
                    auto tk = std::make_unique<FullBatchTask>();
                    tk->bid = bid; tk->B = kRecBig[bid].b; tk->W = kRecBig[bid].w;
                    tk->valid_n = (int)pool[lane][bid].size();
                    tk->items = std::move(pool[lane][bid]);
                    pool[lane][bid].clear();
                    size_t one_sz = (size_t)3 * rec_h * tk->W;
                    tk->tensor_data.assign((size_t)tk->B * one_sz, (__fp16)0.0f);
                    for (int s = 0; s < tk->valid_n; s++) {
                        const auto& ref = tk->items[s];
                        fused_crop_resize_norm<__fp16>(*ref.img, ref.box, rec_h, ref.rw, tk->W,
                                                       tk->tensor_data.data() + (size_t)s * one_sz);
                    }
                    if (lane == 0) batch_q_ane.push(std::move(tk));
                    else           batch_q_gpu.push(std::move(tk));
                };
                DetItem it;
                while (det_q.pop(it)) {
                    for (int i = 0; i < (int)it.boxes.size(); i++) {
                        float cw = std::max(dist(it.boxes[i].p[0], it.boxes[i].p[1]), dist(it.boxes[i].p[2], it.boxes[i].p[3]));
                        float ch = std::max(dist(it.boxes[i].p[0], it.boxes[i].p[3]), dist(it.boxes[i].p[1], it.boxes[i].p[2]));
                        if (cw < 1.f || ch < 1.f) continue;
                        double ratio = (ch / cw >= 1.5f) ? (double)ch / cw : (double)cw / ch;
                        int lrw = std::max(1, std::min(rec_max_w, (int)std::ceil(rec_h * ratio)));
                        int bid = (lrw <= 320) ? 0 : (lrw <= 640 ? 1 : (lrw <= 1280 ? 2 : -1));
                        if (bid >= 0) {
                            int lane = line_lane(i);
                            pool[lane][bid].push_back({it.fi, i, lrw, it.img, it.boxes[i]});
                            if ((int)pool[lane][bid].size() == kRecBig[bid].b) emit(lane, bid);
                        } else {
                            cpu_q.push({it.fi, i, it.img, it.boxes[i], mode != FASTOCR_MODE_ACCURATE});
                        }
                    }
                }
                for (int lane = 0; lane < 2; lane++) {
                    for (int bid = 0; bid < 3; bid++) {
                        emit(lane, bid);
                    }
                }
                } catch (const std::exception& e) {
                    set_fatal(e.what());
                    det_q.close();
                } catch (...) {
                    set_fatal(nullptr);
                    det_q.close();
                }
                batch_q_ane.close();
                batch_q_gpu.close();
            }));

            const bool batch_gpu_s2 = (mode == FASTOCR_MODE_CASCADE && has_srec_s2);
            auto spawn_worker = [&](int lane, CoreMLStatic* models, BoundedQueue<std::unique_ptr<FullBatchTask>>& q) {
                rec_th.emplace_back([&, lane, models] {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    MLMultiArray* in_arr[3] = {nullptr, nullptr, nullptr};
                    @autoreleasepool {
                        for (int b = 0; b < 3; b++) {
                            NSError* err = nil;
                            in_arr[b] = [[MLMultiArray alloc]
                                initWithShape:@[@(kRecBig[b].b), @3, @48, @(kRecBig[b].w)]
                                     dataType:MLMultiArrayDataTypeFloat16
                                        error:&err];
                        }
                    }
                    std::unique_ptr<FullBatchTask> tk;
                    while (q.pop(tk)) {
                        try {
                            if (!in_arr[tk->bid] || !ensure_rec_loaded(lane, false, tk->bid, false)) {
                                // Graceful degradation: route this bucket's lines to MNN CPU workers.
                                for (int s = 0; s < tk->valid_n; s++) {
                                    const auto& ref = tk->items[s];
                                    cpu_q.push({ref.fi, ref.li, ref.img, ref.box, mode != FASTOCR_MODE_ACCURATE});
                                }
                                continue;
                            }
                            std::vector<std::string> txts;
                            std::vector<float> scs, minps;
                            run_coreml_rec_batch(models[tk->bid].model, in_arr[tk->bid],
                                                 tk->tensor_data.data(), tk->B, tk->W, tk->valid_n,
                                                 active_chars, txts, scs, minps);
                            for (int s = 0; s < tk->valid_n; s++) {
                                const auto& ref = tk->items[s];
                                Line& ln = all_lines[ref.fi][ref.li];
                                ln.text = std::move(txts[s]);
                                ln.score = scs[s];
                                if (mode == FASTOCR_MODE_CASCADE && minps[s] < cascade_thr) {
                                    if (batch_gpu_s2 && !srec_s2_failed[tk->bid].load(std::memory_order_acquire)) {
                                        s2_gpu_q.push({ref.fi, ref.li, ref.rw, tk->bid, ref.img, ref.box});
                                    } else {
                                        cpu_q.push({ref.fi, ref.li, ref.img, ref.box, false});
                                    }
                                }
                            }
                        } catch (const std::exception& e) {
                            for (int s = 0; s < tk->valid_n; s++) set_item_err(tk->items[s].fi, e.what());
                        } catch (...) {
                            for (int s = 0; s < tk->valid_n; s++) set_item_err(tk->items[s].fi, "Unknown CoreML rec error");
                        }
                    }
                });
            };

            if (use_ane) spawn_worker(0, rec_ane_big, batch_q_ane);
            if (use_gpu) spawn_worker(1, rec_gpu_big, batch_q_gpu);

            if (batch_gpu_s2) {
                s2_gpu_th = ThreadGuard(std::thread([&] {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    std::vector<S2GpuTask> pool[3];
                    auto flush_b = [&](int b) {
                        if (pool[b].empty()) return;
                        try {
                            std::vector<S2Item> items;
                            items.reserve(pool[b].size());
                            for (const auto& t : pool[b]) {
                                items.push_back({t.img.get(), t.box, t.rw, &all_lines[t.fi][t.li]});
                            }
                            if (!run_srec_s2_gpu_batch(b, items.data(), (int)items.size())) {
                                // Never touch small_nets from s2_gpu_th; route to cpu_q so cpu_th
                                // owns small_nets[w] exclusively (cpu_q stays open until s2_gpu_th joins).
                                for (const auto& t : pool[b]) {
                                    cpu_q.push({t.fi, t.li, t.img, t.box, false});
                                }
                            }
                        } catch (const std::exception& e) {
                            for (const auto& t : pool[b]) set_item_err(t.fi, e.what());
                        } catch (...) {
                            for (const auto& t : pool[b]) set_item_err(t.fi, "Unknown CoreML srec stage-2 error");
                        }
                        pool[b].clear();
                    };
                    S2GpuTask t;
                    while (s2_gpu_q.pop(t)) {
                        int b = t.bid;
                        pool[b].push_back(std::move(t));
                        if ((int)pool[b].size() == kSRecSmall[b].b) flush_b(b);
                    }
                    for (int b = 0; b < 3; b++) flush_b(b);
                }));
            }

            int pool_cap = (mode == FASTOCR_MODE_ACCURATE) ? (int)small_nets.size() : (int)tiny_nets.size();
            int n_cpu = std::max(1, std::min(cpu_workers, pool_cap));
            for (int w = 0; w < n_cpu; w++) {
                cpu_th.emplace_back([&, w] {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
                    CpuRecTask tk;
                    while (cpu_q.pop(tk)) {
                        try {
                            Line& ln = all_lines[tk.fi][tk.li];
                            float minp = 0.f;
                            if (tk.stage1_tiny) {
                                run_mnn_rec_line(*tk.img, tk.box, tiny_nets[w], rec_h, rec_w, rec_max_w,
                                                 chars1, ln.text, ln.score, minp);
                                if (mode == FASTOCR_MODE_CASCADE && minp < cascade_thr) {
                                    run_mnn_rec_line(*tk.img, tk.box, small_nets[w], rec_h, rec_w, rec_max_w,
                                                     chars2, ln.text, ln.score, minp);
                                }
                            } else if (mode == FASTOCR_MODE_CASCADE || mode == FASTOCR_MODE_ACCURATE) {
                                run_mnn_rec_line(*tk.img, tk.box, small_nets[w], rec_h, rec_w, rec_max_w,
                                                 chars2, ln.text, ln.score, minp);
                            }
                        } catch (const std::exception& e) {
                            set_item_err(tk.fi, e.what());
                        } catch (...) {
                            set_item_err(tk.fi, "Unknown MNN rec error");
                        }
                    }
                });
            }

            rec_closer = ThreadGuard(std::thread([&] {
                try {
                    pack_th.join();
                    rec_th.join_all();
                } catch (const std::exception& e) { set_fatal(e.what()); } catch (...) { set_fatal(nullptr); }
                s2_gpu_q.close();
                try {
                    s2_gpu_th.join();
                } catch (const std::exception& e) { set_fatal(e.what()); } catch (...) { set_fatal(nullptr); }
                cpu_q.close();
            }));

            dec_closer.join(); det_th.join(); rec_closer.join();
            cpu_th.join_all();
        }

        double total_ms = now_ms() - t_all0;
        auto* br = new FastOcrBatchResult();
        br->count = count;
        br->total_ms = total_ms;
        br->items = new FastOcrResult[count];
        if (!fatal_err.empty()) {
            for (int i = 0; i < count; i++) {
                if (item_errors[i].empty()) item_errors[i] = "Batch pipeline failed: " + fatal_err;
            }
        }
        for (int i = 0; i < count; i++) {
            int st = item_errors[i].empty() ? 0 : -1;
            auto& lns = all_lines[i];
            lns.erase(std::remove_if(lns.begin(), lns.end(),
                                     [](const Line& l) { return l.text.empty(); }),
                      lns.end());
            float sx = item_scales[i].first, sy = item_scales[i].second;
            if (sx != 1.0f || sy != 1.0f) {
                for (auto& l : lns) {
                    for (int m = 0; m < 4; m++) {
                        l.box.p[m].x = std::nearbyintf(l.box.p[m].x * sx);
                        l.box.p[m].y = std::nearbyintf(l.box.p[m].y * sy);
                    }
                }
            }
            FastOcrResult* one = pack_result(lns, 0, 0, total_ms / std::max(1, count), st, item_errors[i]);
            br->items[i] = *one;
            delete one;
        }
        return br;
    }
};

// ------------------------------------------------------------------ C ABI 异常安全宏
#define FASTOCR_GUARD_BEGIN \
    clear_last_error(); \
    try { \
        @try {

#define FASTOCR_GUARD_END(FAIL_RET) \
        } @catch (NSException* ex) { \
            set_last_error(std::string("Objective-C exception: ") + \
                           (ex.reason ? ex.reason.UTF8String : ex.name.UTF8String)); \
            return (FAIL_RET); \
        } \
    } catch (const std::exception& e) { \
        set_last_error(e.what()); \
        return (FAIL_RET); \
    } catch (...) { \
        set_last_error("Unknown native C++ exception"); \
        return (FAIL_RET); \
    }

// ------------------------------------------------------------------ C ABI 导出实现
extern "C" {

int fastocr_abi_version(void) {
    return FASTOCR_ABI_VERSION;
}

void fastocr_config_init(FastOcrConfig* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->mode = FASTOCR_MODE_CASCADE;
    cfg->det_limit = 1280;
    cfg->det_thresh = 0.3f;
    cfg->box_thresh = 0.6f;
    cfg->unclip_ratio = 1.5f;
    cfg->cascade_thr = 0.5f;
    cfg->rec_engine = FASTOCR_REC_GPU;
    cfg->decoders = 4;
    cfg->cpu_workers = 0;
    cfg->decode_half = 0;
}

const char* fastocr_last_error(void) {
    return g_last_error.c_str();
}

FastOcrEngine* fastocr_create(const FastOcrConfig* cfg) {
    FASTOCR_GUARD_BEGIN
    if (!cfg || !cfg->coreml_dir || !cfg->dict1_path) {
        set_last_error("fastocr_create: coreml_dir and dict1_path are required");
        return nullptr;
    }
    if (cfg->mode < FASTOCR_MODE_CASCADE || cfg->mode > FASTOCR_MODE_TINY) {
        set_last_error("fastocr_create: invalid mode (" + std::to_string(cfg->mode) + ")");
        return nullptr;
    }
    if (cfg->rec_engine < FASTOCR_REC_GPU || cfg->rec_engine > FASTOCR_REC_BOTH) {
        set_last_error("fastocr_create: invalid rec_engine (" + std::to_string(cfg->rec_engine) + ")");
        return nullptr;
    }

    auto eng = std::make_unique<FastOcrEngine>();
    eng->coreml_dir = cfg->coreml_dir;
    eng->mode = cfg->mode;
    eng->det_limit = cfg->det_limit > 0 ? cfg->det_limit : 1280;
    // ABI v3: negative or non-finite (NaN/inf) float thresholds mean "use default"; 0 is a valid value.
    auto pick = [](float v, float dflt) { return (std::isfinite(v) && v >= 0.f) ? v : dflt; };
    eng->det_thresh = pick(cfg->det_thresh, 0.3f);
    eng->box_thresh = pick(cfg->box_thresh, 0.6f);
    eng->unclip = pick(cfg->unclip_ratio, 1.5f);
    eng->cascade_thr = pick(cfg->cascade_thr, 0.5f);
    eng->rec_engine = cfg->rec_engine;
    eng->decoders = cfg->decoders > 0 ? cfg->decoders : 4;
    eng->cpu_workers = cfg->cpu_workers > 0 ? cfg->cpu_workers : (cfg->mode == FASTOCR_MODE_ACCURATE ? 6 : 2);
    eng->decode_half = cfg->decode_half != 0;

    auto load_dict = [](const char* p) {
        std::vector<std::string> v;
        if (!p || !*p) return v;
        std::ifstream f(p);
        std::string l;
        while (std::getline(f, l)) v.push_back(l);
        return v;
    };
    eng->chars1 = load_dict(cfg->dict1_path);
    eng->chars2 = load_dict(cfg->dict2_path);
    if (eng->chars1.empty()) {
        set_last_error("fastocr_create: failed to load dict1_path");
        return nullptr;
    }

    // Verify CoreML model files exist on disk without eagerly compiling/loading every bucket:
    // each bucket is compiled and loaded on first use (ensure_det_loaded / ensure_rec_loaded),
    // cutting startup latency and RSS dramatically on 8 GB Macs.
    {
        int det_ok = 0;
        for (int k = 0; k < kNumDetBuckets; k++) {
            if (coreml_model_exists(eng->coreml_dir + "/" + kDetBuckets[k].fname)) {
                eng->det_present[k].store(true, std::memory_order_relaxed);
                det_ok++;
            }
        }
        if (det_ok == 0) {
            set_last_error("fastocr_create: no CoreML detection buckets could be loaded from " + eng->coreml_dir);
            return nullptr;
        }

        const RecBucketSpec* big_specs = (eng->mode == FASTOCR_MODE_ACCURATE) ? kSRecBig : kRecBig;
        const RecBucketSpec* sml_specs = (eng->mode == FASTOCR_MODE_ACCURATE) ? kSRecSmall : kRecSmall;
        bool all_big_ok = true;
        for (int b = 0; b < 3; b++) {
            eng->rec_big_present[b] = coreml_model_exists(eng->coreml_dir + "/" + big_specs[b].fname);
            if (!eng->rec_big_present[b]) all_big_ok = false;
            eng->rec_small_present[b] = coreml_model_exists(eng->coreml_dir + "/" + sml_specs[b].fname);
        }
        if (all_big_ok) {
            eng->coreml_rec_ready = true;
        } else if (eng->mode != FASTOCR_MODE_ACCURATE) {
            set_last_error("fastocr_create: failed to load required CoreML recognition models in " + eng->coreml_dir);
            return nullptr;
        }
        if (eng->mode == FASTOCR_MODE_CASCADE && eng->rec_engine != FASTOCR_REC_ANE) {
            bool all_s2 = true;
            for (int b = 0; b < 3; b++) {
                eng->srec_s2_present[b] = coreml_model_exists(eng->coreml_dir + "/" + kSRecSmall[b].fname);
                if (!eng->srec_s2_present[b]) all_s2 = false;
            }
            eng->has_srec_s2 = all_s2;
        }
    }

    int nw = std::max(2, eng->cpu_workers);
    if (eng->mode != FASTOCR_MODE_ACCURATE) {
        if (!cfg->tiny_rec_mnn || !*cfg->tiny_rec_mnn) {
            set_last_error("fastocr_create: tiny_rec_mnn is required for cascade/tiny mode (handles >1280px lines)");
            return nullptr;
        }
        if (!eng->tiny_root.load_root(cfg->tiny_rec_mnn, 1, true)) {
            set_last_error(std::string("fastocr_create: failed to load tiny_rec_mnn: ") + cfg->tiny_rec_mnn);
            return nullptr;
        }
        eng->tiny_nets.resize(nw);
        for (int w = 0; w < nw; w++) {
            if (!eng->tiny_nets[w].clone_from(eng->tiny_root, 1, true)) {
                set_last_error("fastocr_create: failed to clone tiny MNN worker");
                return nullptr;
            }
        }
    }
    if (eng->mode == FASTOCR_MODE_CASCADE || eng->mode == FASTOCR_MODE_ACCURATE) {
        if (!cfg->small_rec_mnn || !*cfg->small_rec_mnn || eng->chars2.empty()) {
            set_last_error("fastocr_create: small_rec_mnn and dict2_path are required for cascade/accurate mode");
            return nullptr;
        }
        if (!eng->small_root.load_root(cfg->small_rec_mnn, 1, true)) {
            set_last_error(std::string("fastocr_create: failed to load small_rec_mnn: ") + cfg->small_rec_mnn);
            return nullptr;
        }
        int snw = (eng->mode == FASTOCR_MODE_ACCURATE) ? (eng->coreml_rec_ready ? 2 : std::max(6, nw)) : nw;
        eng->small_nets.resize(snw);
        for (int w = 0; w < snw; w++) {
            if (!eng->small_nets[w].clone_from(eng->small_root, 1, true)) {
                set_last_error("fastocr_create: failed to clone small MNN worker");
                return nullptr;
            }
        }
    }
    return eng.release();
    FASTOCR_GUARD_END(nullptr)
}

void fastocr_destroy(FastOcrEngine* eng) {
    if (!eng) return;
    try {
        // Wait for any in-flight call on this engine to finish before tearing it down.
        eng->run_mu.lock();
        eng->run_mu.unlock();
        delete eng;
    } catch (...) {}
}

FastOcrResult* fastocr_run_bgr_opts(FastOcrEngine* eng, const uint8_t* data, int w, int h, int stride_bytes, int is_rgb,
                                    int use_det, int use_rec) {
    FASTOCR_GUARD_BEGIN
    if (!eng || !data) {
        set_last_error("fastocr_run_bgr_opts: null engine or data");
        return nullptr;
    }
    std::string err;
    if (!validate_dims(w, h, err) || !validate_stride(w, stride_bytes, err)) {
        set_last_error(err);
        return nullptr;
    }
    std::lock_guard<std::mutex> run_lk(eng->run_mu);
    ImageView view;
    view.wrap_external(data, w, h, stride_bytes, is_rgb != 0);
    return eng->run_single_image(view, use_det != 0, use_rec != 0);
    FASTOCR_GUARD_END(nullptr)
}

FastOcrResult* fastocr_run_bgr(FastOcrEngine* eng, const uint8_t* data, int w, int h, int stride_bytes, int is_rgb) {
    return fastocr_run_bgr_opts(eng, data, w, h, stride_bytes, is_rgb, 1, 1);
}

FastOcrResult* fastocr_run_bytes_opts(FastOcrEngine* eng, const uint8_t* buf, size_t len, int use_det, int use_rec) {
    FASTOCR_GUARD_BEGIN
    if (!eng || !buf || len < 4) {
        set_last_error("fastocr_run_bytes_opts: invalid engine or empty buffer");
        return nullptr;
    }
    std::lock_guard<std::mutex> run_lk(eng->run_mu);
    ImageView view;
    std::string err;
    if (!decode_bytes(buf, len, view, eng->decode_half, err)) {
        set_last_error(err);
        return nullptr;
    }
    return eng->run_single_image(view, use_det != 0, use_rec != 0);
    FASTOCR_GUARD_END(nullptr)
}

FastOcrResult* fastocr_run_bytes(FastOcrEngine* eng, const uint8_t* buf, size_t len) {
    return fastocr_run_bytes_opts(eng, buf, len, 1, 1);
}

FastOcrResult* fastocr_run_file_opts(FastOcrEngine* eng, const char* path, int use_det, int use_rec) {
    FASTOCR_GUARD_BEGIN
    if (!eng || !path) {
        set_last_error("fastocr_run_file_opts: null engine or path");
        return nullptr;
    }
    std::lock_guard<std::mutex> run_lk(eng->run_mu);
    ImageView view;
    std::string err;
    if (!decode_file(path, view, eng->decode_half, err)) {
        set_last_error(err);
        return nullptr;
    }
    return eng->run_single_image(view, use_det != 0, use_rec != 0);
    FASTOCR_GUARD_END(nullptr)
}

FastOcrResult* fastocr_run_file(FastOcrEngine* eng, const char* path) {
    return fastocr_run_file_opts(eng, path, 1, 1);
}

void fastocr_free_result(FastOcrResult* res) {
    if (!res) return;
    free_result_contents(*res);
    delete res;
}

FastOcrBatchResult* fastocr_run_files_batch(FastOcrEngine* eng, const char** paths, int n) {
    FASTOCR_GUARD_BEGIN
    if (!eng || !paths || n <= 0) {
        set_last_error("fastocr_run_files_batch: invalid arguments");
        return nullptr;
    }
    std::lock_guard<std::mutex> run_lk(eng->run_mu);
    std::vector<std::string> pvec(n);
    for (int i = 0; i < n; i++) pvec[i] = paths[i] ? paths[i] : "";
    bool half = eng->decode_half;
    return eng->run_batch_generic(n, [&, half](int fi, std::string& err) -> std::shared_ptr<ImageView> {
        auto v = std::make_shared<ImageView>();
        if (!decode_file(pvec[fi], *v, half, err)) return nullptr;
        return v;
    });
    FASTOCR_GUARD_END(nullptr)
}

FastOcrBatchResult* fastocr_run_bgrs_batch(FastOcrEngine* eng,
                                           const uint8_t** ptrs,
                                           const int* ws,
                                           const int* hs,
                                           const int* strides,
                                           const int* is_rgbs,
                                           int n) {
    FASTOCR_GUARD_BEGIN
    if (!eng || !ptrs || !ws || !hs || n <= 0) {
        set_last_error("fastocr_run_bgrs_batch: invalid arguments");
        return nullptr;
    }
    std::lock_guard<std::mutex> run_lk(eng->run_mu);
    return eng->run_batch_generic(n, [&](int fi, std::string& err) -> std::shared_ptr<ImageView> {
        if (!ptrs[fi]) { err = "Null image pointer in batch"; return nullptr; }
        if (!validate_dims(ws[fi], hs[fi], err)) return nullptr;
        if (!validate_stride(ws[fi], strides ? strides[fi] : 0, err)) return nullptr;
        auto v = std::make_shared<ImageView>();
        v->wrap_external(ptrs[fi], ws[fi], hs[fi], strides ? strides[fi] : 0, is_rgbs ? is_rgbs[fi] != 0 : false);
        return v;
    });
    FASTOCR_GUARD_END(nullptr)
}

void fastocr_free_batch_result(FastOcrBatchResult* res) {
    if (!res) return;
    if (res->items) {
        for (int i = 0; i < res->count; i++) free_result_contents(res->items[i]);
        delete[] res->items;
    }
    delete res;
}

} // extern "C"
