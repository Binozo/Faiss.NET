namespace Faiss.Server.Models;

public record IndexStatistics
{
    public required long NTotal { get; init; }
    public required bool IsTrained { get; init; }
}