namespace Faiss.Server.Exceptions;

public class IndexNotFoundException(Guid id)
    : Exception($"Index '{id}' was not found.")
{
    public Guid Id { get; } = id;
}
