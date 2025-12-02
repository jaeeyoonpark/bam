# BaM (GPU-Initiated On-Demand High-Throughput Storage Access) - Claude Context

## 프로젝트 개요

**BaM**은 GPU가 CPU의 개입 없이 NVMe SSD 스토리지에 직접 접근할 수 있도록 하는 시스템 아키텍처입니다 (ASPLOS'23). 그래프 분석, 데이터 분석, 추천 시스템, GNN 등 데이터 의존적인 fine-grained 스토리지 접근이 필요한 애플리케이션을 위한 GPU self-orchestrated storage access를 지원합니다.

### 핵심 특징
- GPU 스레드가 NVMe SSD에 직접 접근 가능
- Fine-grained 소프트웨어 캐시로 I/O 증폭 최소화
- 고처리량 큐를 통한 대규모 동시 I/O 요청 처리
- 여러 NVMe SSD 동시 사용 지원
- Header-only 라이브러리로 제공되는 추상화 레이어 (`bam::array`)

### 원본 코드베이스
Jonas Markussen의 [ssd-gpu-dma](https://github.com/enfiskutensykkel/ssd-gpu-dma)를 기반으로 개발됨

---

## 하드웨어 및 시스템 요구사항

### 필수 하드웨어
- **CPU/시스템**: PCIe P2P를 지원하는 x86 시스템
- **GPU**: NVIDIA Tesla/Datacenter급 GPU (Volta 이상 세대)
  - Tesla V100, A100, H100 권장
  - Tesla T4는 **작동 불가** (256MB BAR 공간만 제공)
  - Volta 이상 필요 (메모리 동기화 primitives 사용)
- **SSD**: NVMe SSD (모든 NVMe SSD 가능, 데이터 손실 위험 있으므로 전용 SSD 사용)
- **PCIe**: `Above 4G Decoding` 지원 (BIOS에서 활성화 필요)
  - 고처리량 구현을 위해 PCIe 스위치 사용 권장 (IOMMU를 거치면 성능 저하)

### 시스템 설정
- **BIOS 설정**:
  - `Above 4G Decoding`: 활성화 (4GB 이상 PCIe 디바이스 메모리 주소 지정)
  - Intel 시스템: `Vt-d` 비활성화
  - AMD 시스템: `IOMMU` 비활성화
  - `ACS`: 비활성화 (옵션이 있는 경우)

- **Linux 설정**:
  - Kernel: 5.x 권장 (5.8.x 테스트 완료, 6.x는 API 변경으로 작동 불가능성)
  - CUDA: 12.3 이상
  - NVIDIA Driver: 440.33 이상
  - CMake: 3.10 이상 (FindCUDA 패키지 필요)
  - GCC: 5.4.0 이상 (C++11 및 POSIX threads 지원)
  - Ubuntu: 20.04 이하 권장 (이후 버전은 P2P 드라이버 호환성 문제 가능)

- **IOMMU 비활성화 확인**:
```bash
cat /proc/cmdline | grep iommu  # iommu=on 또는 intel_iommu=on이 없어야 함
# /etc/default/grub에서 CMDLINE 변수 수정 후 GRUB 재설정
```

- **NVIDIA 드라이버 커널 심볼 컴파일** (예: 드라이버 버전 470.141.03):
```bash
cd /usr/src/nvidia-470.141.03/
sudo make
```

---

## 빌드 명령어

### 1. 서브모듈 초기화 및 빌드 디렉토리 생성
```bash
git submodule update --init --recursive
mkdir -p build
cd build
```

### 2. CMake 설정
```bash
cmake ..
# NVIDIA 드라이버 경로 수동 지정 (필요시)
# cmake .. -DNVIDIA=/usr/src/nvidia-470.141.03/
```

### 3. 라이브러리 빌드
```bash
make libnvm        # 라이브러리 빌드
```

### 4. 벤치마크 빌드
```bash
make benchmarks    # 벤치마크 프로그램 빌드
```

### 5. 커널 모듈 빌드
```bash
cd module
make
```

### 6. 커널 모듈 로드

**NVMe 디바이스 언바인드** (예: /dev/nvme0 → PCI ID: 0000:65:00.0):
```bash
dmesg | grep nvme0  # PCI ID 확인
sudo echo -n "0000:65:00.0" > /sys/bus/pci/devices/0000\:65\:00.0/driver/unbind
```

**모듈 로드/언로드**:
```bash
cd build/module
sudo make load      # /dev/libnvm* 디바이스 파일 생성
sudo make unload    # 모듈 언로드
sudo make reload    # 재로드 (unload + load)
```

### CMake 빌드 옵션
```cmake
nvidia_archs       # NVIDIA compute architectures (기본: "70;80;90")
no_smartio         # SISCI 미사용 (기본: true)
no_module          # 커널 모듈 미빌드 (기본: false)
no_cuda            # CUDA 지원 미사용 (기본: false)
no_cc              # cache-coherent 아키텍처 미가정 (기본: false)
BUILD_SHARED_LIBS  # 공유 라이브러리 빌드 (기본: true)
```

---

## 프로젝트 구조

```
bam/
├── include/              # Header-only 라이브러리 (핵심 추상화 계층)
│   ├── page_cache.h     # BaM 캐시 구현 (가장 중요)
│   ├── nvm_parallel_queue.h  # 고처리량 동시 큐
│   ├── nvm_types.h      # NVM 타입 정의
│   ├── nvm_util.h       # 유틸리티 함수
│   ├── ctrl.h           # NVMe 컨트롤러 관리
│   ├── buffer.h         # DMA 버퍼 관리
│   └── ...
│
├── src/                 # 라이브러리 소스 (libnvm)
│   ├── linux/           # Linux 특화 구현
│   ├── dis/             # SISCI/SmartIO 관련 (선택 사항)
│   ├── ctrl.cpp         # 컨트롤러 관리
│   ├── dma.cpp          # DMA 처리
│   ├── admin.cpp        # NVMe admin 명령
│   └── ...
│
├── module/              # 커널 모듈 (NVMe 디바이스용)
│   ├── Makefile.in      # 커널 모듈 빌드 설정
│   ├── ctrl.c           # 컨트롤러 구현
│   ├── map.c            # 메모리 매핑
│   └── pci.c            # PCI 디바이스 처리
│
├── benchmarks/          # 벤치마크 애플리케이션
│   ├── array/           # Array 추상화 벤치마크
│   ├── block/           # fio-like I/O 스택 벤치마크
│   ├── cache/           # 캐시 성능 벤치마크
│   ├── pattern/         # 접근 패턴 벤치마크
│   ├── readwrite/       # 대용량 데이터셋 R/W
│   ├── bfs/             # 그래프 BFS (EMOGI 기반)
│   ├── cc/              # Connected Components
│   ├── pagerank/        # PageRank
│   ├── sssp/            # Single-Source Shortest Path
│   ├── vectoradd/       # 벡터 덧셈
│   ├── scan/            # 스캔 연산
│   └── reduction/       # 리덕션 연산
│
├── scripts/             # 유틸리티 스크립트
│   ├── unbind.sh        # NVMe 언바인드
│   ├── run_bfs.sh       # BFS 실행
│   └── ...
│
├── asplosaoe/           # ASPLOS AoE 평가 자료
│   └── README.md        # 실행 예제 및 예상 출력
│
├── CMakeLists.txt       # 메인 CMake 설정
├── README.md            # 프로젝트 메인 문서
└── CONTRIBUTING.md      # 기여 가이드
```

### 빌드 출력 디렉토리
```
build/
├── bin/                 # 실행 파일
│   ├── nvm-block-bench  # I/O 스택 벤치마크 (fio-like)
│   ├── nvm-array-bench  # Array 추상화 벤치마크
│   ├── nvm-bfs-bench    # BFS 그래프 벤치마크
│   └── ...
├── lib/                 # 라이브러리 (.so 파일)
│   └── libnvm.so
└── module/              # 커널 모듈
    └── libnvm.ko
```

---

## 주요 아키텍처 및 핵심 구조

### 1. 계층 구조 (Bottom-up)
```
Application (CUDA Kernels)
    ↓
Array Abstraction (bam::array)    ← 프로그래머가 사용하는 추상화
    ↓
Page Cache (page_cache.h)          ← Fine-grained 소프트웨어 캐시
    ↓
High-Throughput Queues             ← GPU 스레드용 동시 큐
    ↓
NVMe I/O Stack                     ← 커널 모듈과 통신
    ↓
Kernel Module (libnvm.ko)          ← NVMe 디바이스 직접 제어
    ↓
NVMe SSD (PCIe P2P)
```

### 2. 핵심 구성 요소

#### A. Array Abstraction (`array_d_t<T>`)
- GPU 코드에서 일반 배열처럼 사용: `(*array)[index]`
- 자동으로 캐시 히트/미스 검사
- 미스 시 NVMe에서 자동으로 데이터 fetch
- Header: `page_cache.h`

#### B. Page Cache (`page_cache_t`, `page_cache_d_t`)
- Cache line 상태 관리:
  - `VALID`: 유효한 데이터
  - `INVALID`: 무효 데이터
  - `BUSY`: I/O 진행 중
  - `DIRTY`: 수정된 데이터
  - `USE`: 사용 중
- Lock-free atomic 연산 사용 (CUDA의 `simt::atomic`)
- 상태 비트 마스크:
  ```c
  #define VALID   0x80000000U
  #define BUSY    0x40000000U
  #define DIRTY   0x20000000U
  #define CNT_SHIFT 29ULL
  #define CNT_MASK 0x1fffffffU
  ```

#### C. Parallel Queue (`nvm_parallel_queue.h`)
- GPU의 대규모 스레드가 동시에 I/O 요청 생성
- High-throughput concurrent queue
- 각 컨트롤러당 여러 큐 지원 (기본: 128개 큐, 각 큐 깊이 1024)

#### D. NVMe Controller (`Controller` 클래스)
- `/dev/libnvm*` 디바이스 파일 관리
- 여러 SSD 지원 (round-robin으로 스레드 그룹 할당)
- Device paths:
  - Samsung SSD: `sam_ctrls_paths[]`
  - Intel SSD: `intel_ctrls_paths[]`

### 3. 데이터 분산 전략
```c
enum data_dist_t {
    REPLICATE = 0,  // 모든 SSD에 복제
    STRIPE = 1      // SSD에 스트라이핑
};
```

### 4. 전형적인 사용 패턴 (예: benchmarks/array/main.cu)
```cuda
// 1. Controller 초기화
std::vector<Controller*> ctrls(n_ctrls);
for (size_t i = 0; i < n_ctrls; i++)
    ctrls[i] = new Controller(ssd_path[i], nvmNamespace, cudaDevice,
                              queueDepth, numQueues);

// 2. Page Cache 생성
page_cache_t* h_pc = new page_cache_t(...);

// 3. Array 생성
range_t<uint64_t>* h_range = new range_t<uint64_t>(...);
array_t<uint64_t>* h_array = new array_t<uint64_t>(...);

// 4. GPU 커널에서 사용
__global__ void kernel(array_d_t<uint64_t>* dr, ...) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 일반 배열처럼 접근 - 자동으로 캐시/스토리지 처리
    uint64_t value = (*dr)[tid];
}
```

---

## 코드 스타일 및 컨벤션

### 1. 언어 표준
- **C**: C99
- **C++**: C++11
- **CUDA**: C++11 with CUDA extensions

### 2. 컴파일 플래그
```cmake
# C 플래그
-Wall -Wextra
-Werror=implicit-function-declaration
-Werror=incompatible-pointer-types
-Werror=int-conversion
-Werror=return-type
-Werror=unused-function
-Werror=unused-variable

# C++ 플래그
-Wall -Wextra -std=c++11

# CUDA NVCC 플래그
-lineinfo -D__CUDA__ -D__CUDACC__ -O3 -std=c++11
-gencode arch=compute_70,code=sm_70  # Volta
-gencode arch=compute_80,code=sm_80  # Ampere
-gencode arch=compute_90,code=sm_90  # Hopper
```

### 3. 빌드 구성
- **Debug**: `-g -DDEBUG`
- **Release**: `-O2`

### 4. 네이밍 컨벤션
- **타입**: `snake_case_t` (예: `page_cache_t`, `array_d_t`)
  - `_t`: host 타입
  - `_d_t`: device 타입 (GPU에서 사용)
- **구조체**: `typedef struct __align__(N) { ... } name_t;`
- **매크로**: `UPPER_CASE` (예: `VALID`, `BUSY`, `INVALID`)
- **함수**: `snake_case` (예: `cuda_err_chk`)
- **변수**: `snake_case` (예: `n_ctrls`, `queue_depth`)

### 5. CUDA 관련 컨벤션
- Device 함수: `__device__`, `__host__`, `__global__` 한정자 사용
- 인라인 함수: `__forceinline__` 사용
- Thread ID 계산 패턴:
  ```cuda
  uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n_threads) { ... }
  ```

### 6. 에러 처리
- CUDA 에러: `cuda_err_chk()` 매크로 사용
- C++ 예외: `std::runtime_error` 사용 (`using error = std::runtime_error;`)
- 디버깅: `fprintf(stderr, ...)` 사용

### 7. 헤더 가드
```c
#ifndef __HEADER_NAME_H__
#define __HEADER_NAME_H__
// ...
#endif
```

### 8. Atomic 연산
- CUDA의 `simt::atomic<T, simt::thread_scope_device>` 사용
- 예: `simt::atomic<uint32_t, simt::thread_scope_device> state;`

---

## 테스트 및 벤치마크 실행 방법

### 전제 조건
- 커널 모듈이 로드되어 있어야 함 (`sudo make load`)
- `/dev/libnvm*` 디바이스 파일이 존재해야 함
- **모든 벤치마크는 sudo로 실행해야 함** (디바이스 파일 직접 접근)

### 1. I/O 스택 벤치마크 (fio-like)
```bash
cd build
sudo ./bin/nvm-block-bench \
    --threads=262144 \      # GPU 스레드 수
    --blk_size=64 \         # CUDA 블록 크기
    --reqs=1 \              # 스레드당 요청 수
    --pages=262144 \        # 캐시 페이지 수
    --queue_depth=1024 \    # 큐 깊이
    --page_size=512 \       # I/O 요청 크기 (bytes)
    --num_blks=2097152 \    # NVMe 블록 수
    --gpu=0 \               # CUDA 디바이스 번호
    --n_ctrls=1 \           # NVMe 컨트롤러 수
    --num_queues=128 \      # 컨트롤러당 큐 수
    --random=true           # 랜덤(true)/순차(false) 접근
```

**출력 예시**:
```
Ops/sec: 1.54596e+06
Effective Bandwidth(GB/S): 0.73717
```

### 2. Array 추상화 + 캐시 벤치마크
```bash
sudo ./bin/nvm-array-bench \
    --threads=$((1024*1024)) \  # 1M 스레드
    --blk_size=64 \
    --reqs=1 \
    --pages=$((1024*1024)) \    # 512MB 캐시 (512 byte/line)
    --queue_depth=1024 \
    --page_size=512 \
    --gpu=0 \
    --n_ctrls=1 \
    --num_queues=128 \
    --random=false              # 순차 접근
```

### 3. 여러 SSD 사용 (2개 Samsung SSD)
```bash
sudo ./bin/nvm-block-bench \
    --threads=262144 \
    --n_ctrls=2 \               # 2개 SSD
    --num_queues=128 \
    # ... (기타 파라미터 동일)
```

### 4. SSD 타입 선택
```bash
# Samsung 980 Pro (기본값 또는 --ssd=0)
sudo ./bin/nvm-array-bench --ssd=0 ...

# Intel Optane (--ssd=1)
sudo ./bin/nvm-array-bench --ssd=1 ...
```

### 5. 그래프 벤치마크 (BFS, CC, PageRank, SSSP)
```bash
# BFS
sudo ./bin/nvm-bfs-bench \
    --input=/path/to/graph/dataset \
    --threads=... \
    --gpu=0 \
    --n_ctrls=1

# Connected Components
sudo ./bin/nvm-cc-bench --input=... ...

# PageRank
sudo ./bin/nvm-pagerank-bench --input=... ...

# SSSP
sudo ./bin/nvm-sssp-bench --input=... ...
```

**Note**: 그래프 데이터셋은 EMOGI 포맷 사용, 전처리 필요

### 6. 벤치마크 스크립트 사용
```bash
cd benchmarks/array
./benchmark.sh  # 여러 설정으로 자동 실행
```

**스크립트 예시** (benchmarks/array/benchmark.sh):
```bash
for C in 1 2 3 4 5 6 7; do  # 컨트롤러 수
    for T in 1024 2048 4096 ...; do  # 스레드 수
        ../../build/bin/nvm-cuda-bench \
            --threads=$T \
            --n_ctrls=$C \
            # ... | grep "IO"
    done
done
```

### 7. 유틸리티 스크립트
```bash
# NVMe 디바이스 언바인드
./scripts/unbind.sh

# HBA 식별
./scripts/identify_hba.sh

# 그래프 벤치마크 실행
./scripts/run_bfs.sh
./scripts/run_cc.sh
```

### 8. 예상 출력 확인
`asplosaoe/` 디렉토리에서 각 벤치마크의 예상 로그 확인:
- `nvm_block_bench_1_sam.log`: 단일 Samsung SSD
- `nvm_array_bench_2_sam.log`: 2개 Samsung SSD
- `nvm_bfs_bench_1_intel.log`: Intel Optane SSD BFS
- 등등

---

## 중요 주의사항 및 개발 팁

### ⚠️ 데이터 안전
- **NVMe SSD에 중요한 데이터를 저장하지 마세요**
- 벤치마크가 SSD에 쓰기 작업을 수행할 수 있음
- 전용 테스트 SSD 사용 권장

### ⚠️ 권한 관리
- 벤치마크는 항상 `sudo`로 실행 필요
- `/dev/libnvm*` 디바이스 파일 직접 접근

### ⚠️ 커널 버전
- **Kernel 6.x는 호환 불가능** (API 변경)
- Kernel 5.8.x 권장
- Ubuntu 20.04 이하 사용 권장

### ⚠️ IOMMU 설정
- IOMMU 활성화 시 P2P 성능 저하
- 디버깅 용이성을 위해 비활성화 권장
- P2P 미사용 시에는 보안을 위해 활성화 권장

### 💡 성능 최적화 팁

1. **PCIe 스위치 사용**: IOMMU를 거치지 않아 고처리량 달성
2. **큐 설정 조정**:
   - `--num_queues`: SSD가 지원하는 최대 큐 수 (일반적으로 128)
   - `--queue_depth`: 큐당 깊이 (일반적으로 1024)
   - SSD 스펙보다 큰 값 지정 시 자동으로 SSD 최대값 사용
3. **캐시 크기**: `--pages` 파라미터로 조정 (각 페이지는 `page_size` 크기)
4. **스레드 수**: GPU 스레드 수가 많을수록 I/O 병렬성 증가

### 💡 개발 가이드

1. **새 애플리케이션 작성**:
   - `benchmarks/` 아래 기존 벤치마크를 템플릿으로 사용
   - `bam::array` 추상화 사용 권장
   - `settings.h`로 커맨드라인 파라미터 정의
   - `CMakeLists.txt` 추가

2. **Header-only 라이브러리**:
   - `include/` 디렉토리의 헤더만 사용
   - CUDA 코드에서 직접 include
   - 예: `#include <page_cache.h>`

3. **디버깅**:
   - `-DDEBUG` 플래그로 빌드: `cmake .. -DCMAKE_BUILD_TYPE=Debug`
   - `fprintf(stderr, ...)` 사용
   - CUDA 에러: `cuda_err_chk()` 매크로 필수

4. **데이터셋 준비** (그래프 애플리케이션):
   - EMOGI 포맷 사용
   - `benchmarks/readwrite` 앱으로 SSD에 쓰기
   - `benchmarks/bam_data_conversion.py` 활용

### 💡 빌드 시 주의사항

1. **NVIDIA 드라이버 심볼**:
   - `Module.symvers` 파일이 없으면 CUDA 지원 없이 빌드됨
   - `/usr/src/nvidia-<version>/`에서 `make` 실행 필수

2. **서브모듈**:
   - 첫 빌드 전 `git submodule update --init --recursive` 필수
   - `include/freestanding/` 등 의존성 포함

3. **CUDA 아키텍처**:
   - `nvidia_archs` CMake 변수로 타겟 아키텍처 지정
   - 기본값: `70;80;90` (Volta, Ampere, Hopper)
   - 특정 GPU만: `cmake .. -Dnvidia_archs="80"`

### 💡 문제 해결

1. **`/dev/libnvm*` 파일이 없는 경우**:
   - 커널 모듈이 로드되었는지 확인: `lsmod | grep libnvm`
   - NVMe 디바이스가 언바인드되었는지 확인
   - `dmesg | tail` 로 커널 로그 확인

2. **CUDA out of memory**:
   - 캐시 크기 축소: `--pages` 값 감소
   - 스레드 수 감소: `--threads` 값 감소

3. **낮은 I/O 성능**:
   - IOMMU 비활성화 확인
   - PCIe 스위치 사용 확인
   - 큐 수/깊이 증가
   - SSD 성능 확인 (`fio` 등으로 검증)

### 📚 추가 자료

- **DeepWiki 문서**: https://deepwiki.com/ZaidQureshi/bam (코드베이스 인덱싱)
- **ASPLOS'23 논문**: 인용 정보는 README.md 참조
- **기여 가이드**: CONTRIBUTING.md
- **ASPLOS AoE 예제**: asplosaoe/README.md (실행 예제 및 예상 출력)

### 🔧 개발 환경 체크리스트

빌드 전 확인 사항:
- [ ] IOMMU 비활성화 (`cat /proc/cmdline | grep iommu`)
- [ ] Above 4G Decoding 활성화 (BIOS)
- [ ] NVIDIA 드라이버 설치 및 심볼 컴파일 완료
- [ ] CUDA 12.3 이상 설치
- [ ] CMake 3.10 이상 설치
- [ ] GCC 5.4.0 이상 설치
- [ ] Tesla급 GPU (Volta 이상) 장착
- [ ] NVMe SSD 장착 (데이터 백업 완료)

런타임 전 확인 사항:
- [ ] 커널 모듈 로드 완료 (`lsmod | grep libnvm`)
- [ ] `/dev/libnvm*` 디바이스 파일 존재
- [ ] NVMe 디바이스 언바인드 완료
- [ ] `sudo` 권한 확보

---

## 프로젝트 상태

- **현재 단계**: 오픈소스 프로토타입 (ASPLOS'23 공개)
- **활발한 개발 중**: 기능 추가 및 개선 진행
- **기여 환영**: PR 및 이슈 제출 권장
- **CI/CD**: 미구축 (기여 환영)

---

## 요약: 빠른 시작 (Quick Start)

```bash
# 1. 빌드
git submodule update --init --recursive
mkdir -p build && cd build
cmake ..
make libnvm -j
make benchmarks -j
cd module && make && cd ..

# 2. NVMe 언바인드 (PCI ID 확인 후)
dmesg | grep nvme0
sudo echo -n "0000:65:00.0" > /sys/bus/pci/devices/0000\:65\:00.0/driver/unbind

# 3. 커널 모듈 로드
cd module
sudo make load

# 4. 벤치마크 실행 (예: I/O 스택)
cd ..
sudo ./bin/nvm-block-bench \
    --threads=262144 --blk_size=64 --reqs=1 \
    --pages=262144 --queue_depth=1024 --page_size=512 \
    --gpu=0 --n_ctrls=1 --num_queues=128 --random=true
```

---

**이 문서는 BaM 프로젝트를 처음 접하는 개발자 및 AI 어시스턴트가 코드베이스를 빠르게 이해하고 작업할 수 있도록 작성되었습니다.**
