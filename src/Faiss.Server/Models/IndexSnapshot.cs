namespace Faiss.Server.Models;

public readonly record struct IndexSnapshot(Guid Id, IndexInfo Info, IndexStatistics Stats);