using Faiss.Server.Models;

namespace Faiss.Server.Exceptions;

public class IndexCapabilityException(IndexCapabilities missing)
    : Exception($"The index does not support '{missing}'.")
{
    public IndexCapabilities Missing { get; } = missing;
}
