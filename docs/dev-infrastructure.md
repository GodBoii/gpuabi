# Development Infrastructure Plan

This document outlines the cloud GPU infrastructure strategy for gpuabi development.

## Overview

Given limited local GPU access, we use cloud GPU providers for development and testing.
The strategy prioritizes cost efficiency while ensuring coverage of both NVIDIA and AMD platforms.

## Provider Comparison

### NVIDIA GPUs (Primary Development)

| Provider | GPU | Price/hr | Pros | Cons |
|----------|-----|----------|------|------|
| [Vast.ai](https://vast.ai/) | A100 80GB | ~$1.20 | Cheapest, marketplace | Variable reliability |
| [Vast.ai](https://vast.ai/) | H100 | ~$1.87 | Cheapest H100 | Variable reliability |
| [RunPod](https://www.runpod.io/) | A100 80GB | ~$1.19 | Good reliability, templates | Slightly more expensive |
| [RunPod](https://www.runpod.io/) | H100 | ~$1.99 | Secure cloud option | Community cloud varies |
| [Lambda Labs](https://lambdalabs.com/) | A100 40GB | ~$1.10 | No egress fees, reliable | Limited availability |
| [Lambda Labs](https://lambdalabs.com/) | H100 | ~$2.49 | Enterprise quality | Higher price |

**Recommendation**: Use **Vast.ai** for iterative development (checkpointable work), **RunPod** for CI/CD, **Lambda Labs** for final validation.

### AMD GPUs (ROCm Validation)

| Provider | GPU | Price/hr | Availability |
|----------|-----|----------|--------------|
| [CUDO Compute](https://www.cudocompute.com/products/gpu-cloud/amd-mi250-300) | MI300X | ~$1.99 | On-demand |
| [CUDO Compute](https://www.cudocompute.com/products/gpu-cloud/amd-mi250-300) | MI250 | ~$5.20 | Limited |
| Cirrascale | MI300X/MI250 | Varies | Long commitment only |

**Recommendation**: Use **CUDO Compute** for AMD testing. MI300X preferred over MI250 (better price/performance).

## Development Tiers

### Tier 1: Local Development (No GPU)
- Code editing, documentation
- Unit tests (mocked GPU)
- Compilation (cross-compile for GPU targets)
- Cost: $0

### Tier 2: Basic GPU Testing ($0.20-0.50/hr)
- RTX 4090 or A10 instances
- Kernel development iteration
- Small model testing (7B parameters)
- Provider: Vast.ai or RunPod

### Tier 3: Full Testing ($1.20-2.00/hr)
- A100 80GB or H100 instances
- Full model testing (70B parameters)
- Performance benchmarking
- Provider: Vast.ai (dev), RunPod (CI)

### Tier 4: AMD Validation ($2.00-5.00/hr)
- MI300X instances
- ROCm compatibility testing
- Cross-vendor performance comparison
- Provider: CUDO Compute

## Development Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                     LOCAL DEVELOPMENT                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │ Code Changes │→ │ Local Build  │→ │ Mock Tests   │           │
│  └──────────────┘  └──────────────┘  └──────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ git push
┌─────────────────────────────────────────────────────────────────┐
│                     CI/CD (GitHub Actions)                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │ Build CUDA   │  │ Build ROCm   │  │ Lint/Format  │           │
│  └──────────────┘  └──────────────┘  └──────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ on PR merge
┌─────────────────────────────────────────────────────────────────┐
│                     GPU TESTING (RunPod)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │ A100 Tests   │  │ H100 Tests   │  │ MI300X Tests │           │
│  │ (RunPod)     │  │ (RunPod)     │  │ (CUDO)       │           │
│  └──────────────┘  └──────────────┘  └──────────────┘           │
└─────────────────────────────────────────────────────────────────┘
```

## Instance Configuration

### Vast.ai Template (NVIDIA Development)

```bash
# vast.ai CLI setup
uv sync --group vastai  # from the repo root (vastai + runpod); or: pip install vastai
vastai set api-key YOUR_API_KEY

# Search for A100 instances
vastai search offers 'gpu_name=A100_PCIE_80GB reliability>0.95 dph<1.5'

# Launch instance with Docker
vastai create instance OFFER_ID \
  --image nvcr.io/nvidia/pytorch:24.01-py3 \
  --disk 100 \
  --onstart-cmd "git clone https://github.com/skelf-labs/gpuabi && cd gpuabi && ./setup.sh"
```

### RunPod Template (CI/CD)

```yaml
# runpod-template.yaml
name: gpuabi-test
gpu: NVIDIA A100 80GB PCIe
container:
  image: nvcr.io/nvidia/cuda:12.3-devel-ubuntu22.04
  volumeMount: /workspace
env:
  - CUDA_HOME=/usr/local/cuda
  - PATH=/usr/local/cuda/bin:$PATH
```

### CUDO Compute (AMD Testing)

```bash
# CUDO CLI
cudo compute create \
  --gpu-type mi300x \
  --gpu-count 1 \
  --image rocm/pytorch:latest \
  --disk 100GB
```

## Docker Images

### NVIDIA Development Image

```dockerfile
# Dockerfile.cuda
FROM nvcr.io/nvidia/cuda:12.3-devel-ubuntu22.04

# Build tools
RUN apt-get update && apt-get install -y \
    build-essential cmake ninja-build git python3-pip

# CUDA libraries
RUN pip3 install torch --index-url https://download.pytorch.org/whl/cu123

# Project setup
WORKDIR /workspace
COPY . .
RUN mkdir build && cd build && cmake .. -DGPU_BACKEND=CUDA && make -j
```

### AMD Development Image

```dockerfile
# Dockerfile.rocm
FROM rocm/pytorch:rocm6.0_ubuntu22.04_py3.10_pytorch_2.1.1

# Build tools
RUN apt-get update && apt-get install -y \
    build-essential cmake ninja-build git

# ROCm setup
ENV ROCM_PATH=/opt/rocm
ENV PATH=$ROCM_PATH/bin:$PATH

# Project setup
WORKDIR /workspace
COPY . .
RUN mkdir build && cd build && cmake .. -DGPU_BACKEND=ROCM && make -j
```

## Cost Optimization Strategies

### 1. Spot/Preemptible Instances

```bash
# Vast.ai interruptible (30-50% cheaper)
vastai create instance OFFER_ID --interruptible

# RunPod spot instances
runpod create pod --gpu A100 --spot
```

**Requirement**: Checkpoint every N iterations to resume after preemption.

### 2. Time-Boxed Development Sessions

```bash
# Auto-shutdown script
#!/bin/bash
# shutdown-timer.sh
HOURS=${1:-2}
echo "Instance will shutdown in $HOURS hours"
sleep ${HOURS}h
vastai stop instance $INSTANCE_ID
```

### 3. Development Cost Estimates

| Activity | GPU | Hours/Week | Cost/Week |
|----------|-----|------------|-----------|
| Kernel dev iteration | RTX 4090 | 20 | $7 |
| Integration testing | A100 | 10 | $12 |
| Performance tuning | H100 | 5 | $10 |
| AMD validation | MI300X | 5 | $10 |
| **Total** | | **40** | **~$39/week** |

Monthly budget estimate: **$150-200**

### 4. Reserved Instances (If Consistent Usage)

| Provider | GPU | Commitment | Savings |
|----------|-----|------------|---------|
| Lambda Labs | H100 | Monthly | ~20% |
| CUDO | MI300X | 12-month | ~25% |

Not recommended for Phase 1 (usage will be sporadic).

## CI/CD Integration

### GitHub Actions Workflow

```yaml
# .github/workflows/gpu-tests.yml
name: GPU Tests

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Build CUDA
        run: |
          docker build -f Dockerfile.cuda -t gpuabi:cuda .
      - name: Build ROCm
        run: |
          docker build -f Dockerfile.rocm -t gpuabi:rocm .

  test-nvidia:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - name: Trigger RunPod Test
        run: |
          curl -X POST https://api.runpod.io/v2/YOUR_ENDPOINT/run \
            -H "Authorization: Bearer ${{ secrets.RUNPOD_API_KEY }}" \
            -d '{"input": {"test": "nvidia", "commit": "${{ github.sha }}"}}'

  test-amd:
    needs: build
    if: github.ref == 'refs/heads/main'  # Only on main (expensive)
    runs-on: ubuntu-latest
    steps:
      - name: Trigger CUDO Test
        run: |
          # AMD tests only on main branch merges
          ./scripts/run-amd-tests.sh ${{ github.sha }}
```

### RunPod Serverless Endpoint

```python
# handler.py (RunPod serverless)
import runpod
import subprocess

def handler(event):
    test_type = event['input'].get('test', 'all')
    commit = event['input'].get('commit', 'main')

    # Clone and checkout
    subprocess.run(['git', 'clone', 'https://github.com/skelf-labs/gpuabi'])
    subprocess.run(['git', 'checkout', commit], cwd='gpuabi')

    # Build and test
    subprocess.run(['./build.sh'], cwd='gpuabi')
    result = subprocess.run(['./run_tests.sh', test_type],
                          cwd='gpuabi', capture_output=True)

    return {
        "status": "success" if result.returncode == 0 else "failed",
        "output": result.stdout.decode(),
        "errors": result.stderr.decode()
    }

runpod.serverless.start({"handler": handler})
```

## Development Session Scripts

### Start Development Session

```bash
#!/bin/bash
# scripts/start-dev.sh

PROVIDER=${1:-vastai}  # vastai, runpod, cudo
GPU=${2:-a100}         # a100, h100, mi300x
HOURS=${3:-4}

case $PROVIDER in
  vastai)
    OFFER=$(vastai search offers "gpu_name~=$GPU reliability>0.95" --raw | jq -r '.[0].id')
    INSTANCE=$(vastai create instance $OFFER --image gpuabi:cuda --disk 100)
    echo "Instance $INSTANCE created. Shutting down in $HOURS hours."
    (sleep ${HOURS}h && vastai stop instance $INSTANCE) &
    ;;
  runpod)
    POD=$(runpod create pod --gpu $GPU --image gpuabi:cuda --volume 100)
    echo "Pod $POD created."
    ;;
  cudo)
    VM=$(cudo compute create --gpu-type $GPU --image gpuabi:rocm)
    echo "VM $VM created."
    ;;
esac
```

### Sync Code to Instance

```bash
#!/bin/bash
# scripts/sync.sh

INSTANCE_IP=$1
rsync -avz --exclude='.git' --exclude='build' \
  . root@$INSTANCE_IP:/workspace/gpuabi/
```

### Run Tests Remotely

```bash
#!/bin/bash
# scripts/remote-test.sh

INSTANCE_IP=$1
TEST_SUITE=${2:-all}

ssh root@$INSTANCE_IP "cd /workspace/gpuabi && ./run_tests.sh $TEST_SUITE"
```

## Checkpointing Strategy

For preemptible instances, implement checkpointing:

```cpp
// checkpoint.h
struct Checkpoint {
  uint32_t iteration;
  uint32_t test_index;
  std::vector<TestResult> completed_tests;

  void save(const std::string& path);
  static Checkpoint load(const std::string& path);
};

// In test runner
void run_tests() {
  Checkpoint ckpt = Checkpoint::load("checkpoint.bin");

  for (int i = ckpt.test_index; i < tests.size(); i++) {
    run_test(tests[i]);
    ckpt.test_index = i + 1;
    ckpt.save("checkpoint.bin");  // Save after each test
  }
}
```

## Phase 1 Infrastructure Milestones

| Week | Focus | Provider | Est. Cost |
|------|-------|----------|-----------|
| 1-2 | Local setup, mocked tests | None | $0 |
| 3-4 | Basic CUDA kernel dev | Vast.ai (RTX 4090) | $20 |
| 5-6 | Runtime loop on A100 | Vast.ai (A100) | $40 |
| 7-8 | Full integration tests | RunPod (A100) | $40 |
| 9-10 | ROCm port and testing | CUDO (MI300X) | $50 |
| 11-12 | Performance tuning | Mixed | $50 |

**Phase 1 Total Estimate: ~$200**

## Security Considerations

1. **API Keys**: Store in GitHub Secrets, never in code
2. **SSH Keys**: Generate per-session, rotate regularly
3. **Data**: Don't store sensitive data on cloud instances
4. **Instances**: Destroy after use, don't leave running

## Backup Providers

If primary providers are unavailable:

| Primary | Backup | Notes |
|---------|--------|-------|
| Vast.ai | TensorDock | Similar marketplace model |
| RunPod | CoreWeave | Higher cost, more reliable |
| CUDO | Cirrascale | May require commitment |
| Lambda Labs | GCP/AWS | Much higher cost, last resort |

## Sources

- [Top Cloud GPU Providers - RunPod](https://www.runpod.io/articles/guides/top-cloud-gpu-providers)
- [RunPod vs Vast.ai Comparison](https://www.poolcompute.com/compare/runpod-vs-vast-ai)
- [Cheapest GPU Clouds 2025](https://www.thundercompute.com/blog/cheapest-cloud-gpu-providers-in-2025)
- [AMD MI250/300 Cloud - CUDO](https://www.cudocompute.com/products/gpu-cloud/amd-mi250-300)
- [AMD Data Center GPUs Explained](https://www.bentoml.com/blog/amd-data-center-gpus-mi250x-mi300x-mi350x-and-beyond)
