using System.Text.Json.Serialization;
using Faiss.Server.Models;

namespace Faiss.Server;

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower)]
[JsonSerializable(typeof(CreateIndexRequest))]
[JsonSerializable(typeof(AddFloatVectorsRequest))]
[JsonSerializable(typeof(AddBinaryVectorsRequest))]
[JsonSerializable(typeof(IReadOnlyList<IndexResponse>))]
internal partial class AppJsonContext : JsonSerializerContext;