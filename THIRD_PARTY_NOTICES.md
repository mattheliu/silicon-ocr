# Third-Party Notices

This distribution (`silicon-ocr`) statically links or redistributes components from the following open-source projects.

---

## 1. MNN (Alibaba Mobile Neural Network)

- **Project**: https://github.com/alibaba/MNN
- **Version**: 3.6.2
- **License**: Apache License, Version 2.0
- **Copyright**: Copyright © 2018, Alibaba Group Holding Limited (as stated in the MNN source headers).
- **Modifications**: Built as a static CPU+ARM82 library (`MNN_METAL=OFF`, `CMAKE_OSX_DEPLOYMENT_TARGET=14.0`). Silenced the startup stdout banner (`The device supports: ...`) in `source/backend/cpu/CPURuntime.cpp` and redirected `MNN_PRINT` and `MNN_ERROR` in `include/MNN/MNNDefine.h` to `stderr` so CLI stdout remains clean.

Licensed under the Apache License, Version 2.0 (see the `LICENSE` file distributed with this package for the full text of the Apache License 2.0).

MNN statically embeds the following third-party libraries:

### 1.1 half — IEEE 754-based half-precision floating point library (`3rd_party/half/half.hpp`)

- **Project**: https://half.sourceforge.net/
- **License**: MIT License
- **Copyright**: Copyright (c) 2012-2017 Christian Rau <rauy@users.sourceforge.net>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### 1.2 FlatBuffers (`3rd_party/flatbuffers`)

- **Project**: https://github.com/google/flatbuffers
- **License**: Apache License, Version 2.0
- **Copyright**: Copyright 2014 Google Inc. All rights reserved.

Licensed under the Apache License, Version 2.0 (see the `LICENSE` file distributed with this package for the full text of the Apache License 2.0).

### 1.3 Skia-derived matrix code (`source/cv/Matrix_CV.cpp`, `source/cv/SkNx.h`, `source/cv/SkNx_neon.h`, `include/MNN/Matrix.h`, `include/MNN/Rect.h`)

- **Origin**: Skia graphics library (https://skia.org), as shipped in MNN with `3rd_party/lic/skia_license`
- **License**: BSD-3-Clause (Google)
- **Copyright**: Copyright 2006 The Android Open Source Project; Copyright 2015 Google Inc.; license text below as distributed by MNN (Copyright (c) 2011 Google Inc.)

```
Copyright (c) 2011 Google Inc. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
   * Neither the name of Google Inc. nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### 1.4 TensorFlow-derived code

MNN's `source/backend/cpu/CPUNonMaxSuppressionV2.cpp` is edited from TensorFlow's `non_max_suppression_op.cc` (https://github.com/tensorflow/tensorflow) and is linked into this library. Copyright 2015 The TensorFlow Authors. All Rights Reserved. Licensed under the Apache License, Version 2.0 (full text in the `LICENSE` file distributed with this package); MNN distributes the same terms as `3rd_party/lic/tensorflow_license`.

---

## 2. libjpeg-turbo

- **Project**: https://github.com/libjpeg-turbo/libjpeg-turbo
- **Version**: 3.1.0
- **Licenses**: IJG License, Modified (3-clause) BSD License, and zlib License.

This software is based in part on the work of the Independent JPEG Group.

### libjpeg-turbo License Summary

libjpeg-turbo is covered by two compatible BSD-style open source licenses:

- **The IJG (Independent JPEG Group) License**: applies to the libjpeg API library and associated programs. Note that the libjpeg-turbo SIMD source code bears the zlib License, whose terms are subsumed by the IJG License in the context of the overall libjpeg API library.
- **The Modified (3-clause) BSD License**: applies to the TurboJPEG API library and build system.

### The Modified (3-clause) BSD License

Copyright (C)2009-2024 D. R. Commander.  All Rights Reserved.
Copyright (C)2015 Viktor Szathmáry.  All Rights Reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
- Neither the name of the libjpeg-turbo Project nor the names of its
  contributors may be used to endorse or promote products derived from this
  software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS",
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

---

## 3. PaddleOCR Pre-trained Models (distributed separately in the model bundle)

- **Project**: https://github.com/PaddlePaddle/PaddleOCR
- **Copyright**: Copyright (c) PaddlePaddle Authors.
- **License**: Apache License, Version 2.0.
- **Modifications**: PP-OCRv6 (`small_det`, `tiny_rec`, `small_rec`) weights and character dictionaries are converted into static-shape FP16 CoreML `.mlpackage` buckets (with in-graph `reduce_argmax` / `reduce_max` appended to recognition models) and FP16 MNN fallback models. See `LICENSE` and `NOTICE.md` inside the model bundle archive.
