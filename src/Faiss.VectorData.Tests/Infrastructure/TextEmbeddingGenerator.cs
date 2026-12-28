using System.Globalization;
using Microsoft.Extensions.AI;

namespace Faiss.VectorData.Tests.Infrastructure;

/// <summary>Turns text like "1 2 3" into the vector [1, 2, 3] and records how it was called.</summary>
internal sealed class TextEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<float>>
{
    public List<string[]> Batches { get; } = [];

    public CancellationToken LastCancellationToken { get; private set; }

    /// <summary>Added to every component, so that tests can tell which generator was used.</summary>
    public float Offset { get; init; }

    /// <summary>Runs before the embeddings are returned. Use it to fail or to wait.</summary>
    public Func<Task>? BeforeReturn { get; set; }

    public async Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        string[] batch = values.ToArray();
        Batches.Add(batch);
        LastCancellationToken = cancellationToken;

        if (BeforeReturn is not null)
            await BeforeReturn();

        return new GeneratedEmbeddings<Embedding<float>>(batch.Select(text => new Embedding<float>(Parse(text))));
    }

    private float[] Parse(string text) => text.Split(' ').Select(part => float.Parse(part, CultureInfo.InvariantCulture) + Offset).ToArray();

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
