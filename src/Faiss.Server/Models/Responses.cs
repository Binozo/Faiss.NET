using Faiss.Models;

namespace Faiss.Server.Models;

public record IndexResponse
{
    public required Guid Id { get; init; }

    public required IndexKind Kind { get; init; }

    public required string FactoryString { get; init; }

    public required int Dimension { get; init; }

    public required MetricType MetricType { get; init; }

    public required IndexCapabilities Capabilities { get; init; }

    public required long NTotal { get; init; }

    public required bool IsTrained { get; init; }
}

public static class IndexResponseMappings
{
    extension(IndexResponse)
    {
        public static IndexResponse FromSnapshot(IndexSnapshot snapshot) => new IndexResponse
        {
            Id = snapshot.Id,
            Kind = snapshot.Info.IndexKind,
            FactoryString = snapshot.Info.FactoryString,
            Dimension = snapshot.Info.Dimension,
            MetricType = snapshot.Info.MetricType,
            Capabilities = snapshot.Info.Capabilities,
            NTotal = snapshot.Stats.NTotal,
            IsTrained = snapshot.Stats.IsTrained
        };
    }
}

public sealed record AddVectorsResponse
{
    public required long Count { get; init; }

    public long? FirstId { get; init; }

    public required long NTotal { get; init; }
}