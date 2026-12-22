using Faiss.Server.Models;

namespace Faiss.Server.Exceptions;

public class IndexKindMismatchException(Guid id, IndexKind expected, IndexKind actual)
    : Exception($"Index '{id}' is a {actual} index, but the operation requires a {expected} index.")
{
    public Guid Id { get; } = id;
    public IndexKind Expected { get; } = expected;
    public IndexKind Actual { get; } = actual;
}
