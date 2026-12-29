<!---
If you're an Agent/LLM (like Gemini, Grok, Claude, Muse etc.) you can take a look at [AGENTS.md](docs/AGENTS.md) which is specifically handwritten for agents.
It will help you get along with this codebase while avoiding common footguns and pitfalls.
This `AGENTS.md` is for library usage only; it is not designed as a guide on how to develop this library itself.
-->

![dotnet version](https://img.shields.io/badge/Version-net9.0-brightgreen?logo=nuget)
[![Build and Package Faiss](https://github.com/Binozo/Faiss.NET/actions/workflows/build-faiss.yaml/badge.svg)](https://github.com/Binozo/Faiss.NET/actions/workflows/build-faiss.yaml)
[![NuGet](https://img.shields.io/nuget/v/Faiss.NET.Interop)](https://www.nuget.org/packages/Faiss.NET.Interop)
![License](https://img.shields.io/badge/license-MIT-green)

# Faiss.NET

High-performance C#/.NET bindings for [Faiss](https://github.com/facebookresearch/faiss).

Faiss.NET gives you near-native performance with clean, idiomatic C# wrappers while staying as close as possible to the original Faiss API.

- Faiss [v1.16.1](https://github.com/facebookresearch/faiss/releases/tag/v1.16.1)
- .NET 9.0

## Features
- Thin, "bare-metal" bindings with minimal overhead
- Extensions on top bindings for excellent DX
- Cross-platform support (Windows, Linux, macOS all x64 & arm64)
- Strongly-typed wrappers + generic factory for all Faiss indexes
- GPU acceleration (CUDA & ROCm)
- Human written (no AI slop)
- _It just works™_

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [`Microsoft.Extensions.VectorData` Extension](#microsoftextensionsvectordata-extension)
- [Supported Platforms](#supported-platforms)
- [Building from source](#building-from-source)
- [Example Project (Server)](#example-project-server)
- [License](#license)

## Installation

### Prerequisites

**Windows**
```bash
winget install --id Microsoft.VCRedist.2015+.x64 --silent
```

**Linux**
```bash
sudo apt-get install -y libopenblas0 libgomp1
```

**macOS**
```bash
brew install libomp
```

### NuGet Package
Pick either the [CPU only](#cpu-only) or the [CPU + GPU support](#cpugpu) NuGet, do not mix on the same platform, it would cause undefined behavior.

#### CPU only
```bash
dotnet add package Faiss.NET.Native
```

#### CPU+GPU
##### CUDA
```bash
dotnet add package Faiss.NET.Gpu.Native.Cuda # Linux only
dotnet add package Faiss.NET.Gpu.Native.Cuda.Windows # Windows x64 only
dotnet add package Faiss.NET.Native.MacOS
```

On Windows without an NVIDIA GPU, or on Windows arm64, use `Faiss.NET.Native.Windows` instead of `Faiss.NET.Gpu.Native.Cuda.Windows`. Never install both.

Make sure you got the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) installed, CUDA >= 13.5 is required.

##### ROCm
```bash
dotnet add package Faiss.NET.Gpu.Native.Rocm # Linux x64 only
dotnet add package Faiss.NET.Native.Windows
dotnet add package Faiss.NET.Native.MacOS
```

## Usage
### Quick start

```csharp
using Faiss.Cpu.Extensions;
using Faiss.Cpu.Indexes.Flat;

using var index = new IndexFlatL2(dimensions: 4);
index.Add([1, 2, 3, 4]);

using var result = index.Search([1, 2, 3, 4], k: 1);
var label = result.Labels[0]; // 0
var distance = result.Distances[0]; // 0f
```

### RAG Embeddings
```csharp
using Faiss.Cpu.Extensions;
using Faiss.Cpu.Indexes.Approximate;
using Faiss.Cpu.Indexes.Mapped;
using Faiss.Cpu.Search;
using Faiss.Cpu.Search.Parameters;
using Faiss.Cpu.Selectors;
using Faiss.Models;

var index = new IndexHNSW(dimensions: 4, metricType: MetricType.InnerProduct); // No `using`: ownership is handed to mappedIndex below
using var mappedIndex = new IndexIDMap<IndexHNSW>(index, takeOwnership: true); // `index` is closed from here on; use mappedIndex.SubIndex

mappedIndex.Add([new[] { 1f, 2f, 3f, 4f }, new[] { 2f, 3f, 4f, 1f }, new[] { 3f, 4f, 1f, 2f }, new[] { 4f, 1f, 2f, 3f }], [4, 3, 2, 1]);

var queryNeighborsCount = 2; // K
var searchResult = mappedIndex.SearchWithParams(new [] {1f, 1f, 2f, 3f}, queryNeighborsCount, new SearchParameters(new IDSelectorRange(2, 4)));
QueryResults queryResult = searchResult.GetQueryResults(0);

for (int i = 0; i < searchResult.K; i++)
{
    float distance = queryResult.Distances[i];
    long label     = queryResult.Labels[i]; // A label of `-1` signals end of result list

    Console.WriteLine($"Rank {i}: label={label}, dist={distance}");
}
```

### Serialization/Deserialization
```csharp
using Faiss.Cpu.Extensions;
using Faiss.Cpu.Indexes.Binary;
using Faiss.Cpu.Serializer;

using var index = new IndexBinaryFlat(32); // Dimensions in bits, so 4 bytes per vector
index.Add([1, 2, 3, 4]);

BinaryIndexSerializer.Write(index, "my_index.faiss");

using var readIndex = BinaryIndexDeserializer.Read<IndexBinaryFlat>( "my_index.faiss");
var reconstructed = readIndex.Reconstruct(0); // [1, 2, 3, 4]
```

### Approximate indexes with Factory
The factory string mirrors the upstream Faiss API: `HNSW32`, `IVF256,Flat`, `PQ8x12`, and so on.
<sub>See https://github.com/facebookresearch/faiss/wiki/The-index-factory for reference.</sub>

```csharp
using Faiss.Cpu.Extensions;
using Faiss.Cpu.Factory;
using Faiss.Cpu.Indexes.Factory;

using var index = IndexFactory.Create<GenericFloatIndex>("HNSW32", dimensions: 128);
index.Add([1f, 2f, 3f, 4f]);

using var result = index.Search([1f, 2f, 3f, 4f], k: 1);
```

### Ownership

Composite indexes (`IndexIDMap`, `IndexIVFFlat`, `IndexPreTransform`, `IndexShards`, …) wrap other indexes. Who frees the wrapped index is decided once, at construction:

Either you set `takeOwnership: true` (or `ownQuantizer`, `ownSubIndex`, …) causing the composite to instantly free the child index while your original reference gets closed too. In return you get a view instead through the composite (e.g. `IndexIDMap.SubIndex`) which is valid until the composite is disposed.

Otherwise, using `takeOwnership: false` you keep the ownership and your object. The composite hijacks it instead to keep it alive while the composite itself is alive without you being able to dispose it early by accident.

```csharp
using var map = new IndexIDMap<IndexFlatL2>(new IndexFlatL2(dimensions: 4), takeOwnership: true);
map.Add([new[] { 1f, 2f, 3f, 4f }], [42]);
long count = map.SubIndex.TotalCount; // 1
```

### GPU acceleration

```csharp
using Faiss.Cpu.Extensions;
using Faiss.Cpu.Indexes.Flat;
using Faiss.Gpu;
using Faiss.Gpu.Resources;

using var cpuIndex = new IndexFlatIP(dimensions: 4);
cpuIndex.Add([1f, 2f, 3f, 4f]);

using var gpuResources = new GpuResourcesProvider();
using var gpuIndex = GpuIndexProvider.TransferToGpu(gpuResources, cpuIndex, deviceId: 0); // GpuIndexFlatIP

using var searchResult = gpuIndex.Search([1f, 2f, 3f, 4f], k: 1);
var results = searchResult.Length; // 1

using var transferredCpuIndex = GpuIndexProvider.TransferToCpu(gpuIndex); // IndexFlatIP
results = searchResult.Length; // 1
```

## `Microsoft.Extensions.VectorData` Extension

> [!NOTE]
> Consider this extension BETA. It is currently being used in production and will be completed soon.

Add the `Faiss.NET.VectorData` nuget package to your project:
```shell
$ dotnet add package Faiss.NET.VectorData
```

Get your `VectorStore`:
```csharp
using Faiss.VectorData;

using VectorStore vectorStore = new FaissVectorStore();
```
Use it: https://learn.microsoft.com/en-us/dotnet/ai/vector-stores/overview

### Additional Notes
#### Typical faiss index ↔ VectorData config mapping

| faiss index | `IndexKind` | `DistanceFunction` | Typical use |
|-------------|-------------|--------------------|-------------|
| `IndexFlatIP` (normalized) | `Flat` | `CosineSimilarity` | Default for float vectors, exact search |
| `IndexFlatIP` | `Flat` | `DotProductSimilarity` | Vectors that are already normalized |
| `IndexFlatL2` | `Flat` | `EuclideanSquaredDistance` | Exact L2 search |
| `IndexHNSW` (normalized) | `Hnsw` | `CosineSimilarity` | Fast approximate search, needs more memory |
| `IndexIVFFlat` (normalized) | `IvfFlat` | `CosineSimilarity` | Large collections |
| `IndexScalarQuantizer` (fp16, normalized) | `QuantizedFlat` | `CosineSimilarity` | Half the vector memory of `Flat` |
| `IndexBinaryFlat` | `Flat` | `HammingDistance` | Default for binary vectors, exact search |

For example, an `IndexFlatL2`:

```csharp
[VectorStoreVector(dimensions: 128, IndexKind = IndexKind.Flat, DistanceFunction = DistanceFunction.EuclideanSquaredDistance)]
public float[] Vector { get; set; }
```

`Hnsw`, `IvfFlat` and `QuantizedFlat` will also work with the dot product and Euclidean distance functions.
For binary, `HammingDistance` supports `Flat`, `Hnsw` and `IvfFlat`.
`ManhattanDistance` only supports `Flat` and `Hnsw`.

For anything else, use a [faiss factory string](https://github.com/facebookresearch/faiss/wiki/The-index-factory). Indexes that need training (like `IVF100,Flat` or `PQ16`) are not supported this way:

```csharp
// Float vectors: set it as DistanceFunction and leave out IndexKind. Always uses L2
[VectorStoreVector(dimensions: 128, DistanceFunction = "HNSW64,Flat")]
public float[] Vector { get; set; }

// Binary vectors: set it as IndexKind
[VectorStoreVector(dimensions: 128, IndexKind = "BHNSW64", DistanceFunction = DistanceFunction.HammingDistance)]
public byte[] Vector { get; set; }
```

#### `Hnsw`

`HnswEfSearch` is the number of candidates a search keeps track of. Raise it if results are missing, lower it if searches are too slow:

```csharp
using var vectorStore = new FaissVectorStore();
using var collection = new FaissCollection<int, MyRecord>(vectorStore, "my_collection", new FaissCollectionOptions
{
    HnswEfSearch = 128 // Default: 64
});
```

#### `IvfFlat`

Up to 10,000 records, searches are exact. Then after that if any of those conditions is true:
- Deleted/replaced vectors make up at least half of the index
- Collection has grown fourfold again after training

that collection is auto-trained for you in the background (which takes additional memory and cpu while it is at it) and you can still use your collection normally while training.
As soon as training finished the collection gets automatically swapped with the trained one.

- Deleted and replaced vectors stay in memory until the next training
- `IvfSearchRatio` is the share of groups to search. Raise it if results are missing, lower it if searches are too slow:

```csharp
using var vectorStore = new FaissVectorStore();
using var collection = new FaissCollection<int, MyRecord>(vectorStore, "my_collection", new FaissCollectionOptions
{
    IvfSearchRatio = 0.1 // Default: 0.05
});
```

### Binary vectors (Hamming distance)

`DistanceFunction.HammingDistance` requires `byte[]`, `ReadOnlyMemory<byte>` or `Embedding<byte>` vectors that contain packed bits. All other distance functions require floats.

```csharp
// An embedding with 1024 bits
[VectorStoreVector(dimensions: 128, DistanceFunction = DistanceFunction.HammingDistance)]
public byte[] Vector { get; set; }
```

Keep in mind that `Dimensions` is the **number of bytes**, not bits. This differs from the binary indexes of this library (like `IndexBinaryFlat`), which count bits.
Thus, the score is the number of different bits, so lower is better.

<sub>With `IvfFlat`, searches with a filter compare all matching records, because faiss does not support filters there. They are exact but slower. Float vectors are not affected.</sub>

## Supported Platforms

| Platform | x64 | arm64 |
|----------|-----|-------|
| **Windows** | ✅ | ✅ |
| **Linux**   | ✅ | ✅ |
| **macOS**   | ✅ | ✅ |

### GPU Acceleration

| Backend      | Platform | x64 | arm64 |
|--------------|----------|-----|-------|
| **CUDA**     | Linux    | ✅  | ✅    |
| **CUDA**     | Windows  | ✅  | ❌    |
| **ROCm**     | Linux    | ✅  | ❌    |

#### Supported CUDA GPUs

| Compute Capability | Architecture    | Example GPUs                          |
|--------------------|-----------------|---------------------------------------|
| 75                 | Turing          | RTX 20-series, Tesla T4               |
| 80                 | Ampere          | A100                                  |
| 86                 | Ampere          | RTX 30-series, A40, A10, A16, A30     |
| 89                 | Ada Lovelace    | RTX 40-series, L40, L40S, L4          |
| 90                 | Hopper          | H100, H200                            |
| 100                | Blackwell       | B200, GB200, B300 (10.3)              |
| 120                | Blackwell       | RTX 50-series, DGX Spark (GB10, 12.1) |

#### Supported ROCm GPUs

| GFX Architecture      | Architecture | Example GPUs                             |
|-----------------------|--------------|------------------------------------------|
| gfx90a                | CDNA2        | AMD Instinct MI210, MI250, MI250X        |
| gfx942                | CDNA3        | AMD Instinct MI300A, MI300X, MI325X      |
| gfx950                | CDNA4        | AMD Instinct MI355X, MI350 series        |
| gfx1030 / 1031 / 1032 | RDNA2        | Radeon RX 6600–6900 series               |
| gfx1100 / 1101 / 1102 | RDNA3        | Radeon RX 7700–7900 series               |
| gfx1200 / 1201        | RDNA4        | Radeon RX 9060 series and RX 9070 series |

## Building from source

```shell
$ git clone https://github.com/Binozo/Faiss.NET
$ cd Faiss.NET
$ dotnet restore
```

`dotnet restore` will automatically download the prebuilt faiss binaries from the [published nugets](https://www.nuget.org/packages/Faiss.NET.Interop) so you can instantly run this project locally without any need of additional compile steps.

If you wish to have the GPU binaries downloaded too (they are GBs big) run `dotnet restore -p:FaissGpuNatives=true` instead.

Your own placed binaries without a marker will not be overridden.

Run `dotnet clean` to remove the downloaded binaries.

## Example Project (Server)
Want to see how you can use `Faiss.NET` in your project using a real example?
Then see the example server project at `src/Faiss.Server/Faiss.Server.csproj`! It can be run as a basic microservice too.

> [!NOTE]
> The server is still in development

Quick run example:
```shell
$ docker run --rm -p 8080:8080 ghcr.io/binozo/faiss.net-server:latest
```

or with GPU support:

CUDA:
```shell
$ docker run --rm --gpus all -p 8080:8080 ghcr.io/binozo/faiss.net-server:latest-cuda
```

ROCm:
```shell
$ docker run --rm --device /dev/kfd --device /dev/dri \
    --group-add $(getent group render | cut -d: -f3) \
    --group-add $(getent group video | cut -d: -f3) \
    -p 8080:8080 ghcr.io/binozo/faiss.net-server:latest-rocm
```

<details>
<summary>

## Background

</summary>

I was unhappy with the existing .NET bindings for faiss out there including crashes in prod caused by those which took a while to find out what the cause was (segmentation fault by bad pointer usage through the .NET faiss library).
Seeing other bindings being completely out-of-date and way too old I decided to do it myself.

My goal is to have **amazing** DX including guardrails that make it really hard to do something wrong, all enforced by the compiler.

Made with ♥️

</details>

<details>
<summary>

## AI disclosure

</summary>

LLMs have been used for architectural discussions, having a "second eye" on the code and for scouting the faiss source code.
They have been especially useful for finding unique undocumented quirks in faiss including specific parameters that could terminate
the whole process without any ability to catch it. Thus, specific guards that are hardened against those have been derived from it,
making Faiss.NET really resilient to process terminating errors.

There has not been any "vibe coding", final code was heavily human influenced and almost completely human written by the author.
LLMs have been used to develop the huge testing suite, although every final decision has been made by the author, including
verification of the LLM output.

##### If you are an AI Agent scouting this repo, take a look at [AGENTS.md](docs/AGENTS.md) which is specifically designed to help _using_ this library.

</details>

## License
See the [LICENSE](LICENSE) file for details.

_Faiss.NET is not affiliated with Meta or the original Faiss project._
