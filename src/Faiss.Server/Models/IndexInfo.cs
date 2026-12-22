using Faiss.Models;

namespace Faiss.Server.Models;

public record IndexInfo
{
    public required IndexKind IndexKind { get; init; }
    public required string FactoryString { get; init; }
    public required int Dimension { get; init; }
    public required MetricType MetricType { get; init; }
    public required IndexCapabilities Capabilities  { get; init; }
}