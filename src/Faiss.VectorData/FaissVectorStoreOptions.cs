using Microsoft.Extensions.AI;

namespace Faiss.VectorData;

public sealed class FaissVectorStoreOptions
{
    public IEmbeddingGenerator? EmbeddingGenerator { get; set; }
}