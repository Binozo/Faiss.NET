using Faiss.VectorData.Tests.Infrastructure;
using Microsoft.Extensions.AI;

namespace Faiss.VectorData.Tests.Embeddings;

/// <summary>How generators are called. Which one is chosen is covered by the conformance suite.</summary>
public class EmbeddingGenerationTests
{
    private readonly TextEmbeddingGenerator _generator = new();

    private async Task<VectorStoreCollection<int, TextNote>> CreateAsync(int batchSize = 100)
    {
        var store = new FaissVectorStore(new FaissVectorStoreOptions { EmbeddingGenerator = _generator });
        var collection = new FaissCollection<int, TextNote>(store, "notes", new FaissCollectionOptions { BatchSize = batchSize });
        await collection.EnsureCollectionExistsAsync();
        return collection;
    }

    [Fact]
    public async Task Upsert_GeneratesOncePerChunk()
    {
        var collection = await CreateAsync(batchSize: 2);

        await collection.UpsertAsync([new TextNote { Id = 1, Text = "1 0 0" }, new TextNote { Id = 2, Text = "2 0 0" }, new TextNote { Id = 3, Text = "3 0 0" }]);

        Assert.Equal([["1 0 0", "2 0 0"], ["3 0 0"]], _generator.Batches);
        Assert.Equal([3, 2, 1], await collection.SearchAsync("4 0 0", top: 3).Select(hit => hit.Record.Id).ToListAsync());
    }

    [Fact]
    public async Task GeneratorOfTheCollection_WinsOverTheOneOfTheStore()
    {
        var specific = new TextEmbeddingGenerator();
        var store = new FaissVectorStore(new FaissVectorStoreOptions { EmbeddingGenerator = _generator });
        var collection = new FaissCollection<int, TextNote>(store, "notes", new FaissCollectionOptions { EmbeddingGenerator = specific });
        await collection.EnsureCollectionExistsAsync();

        await collection.UpsertAsync(new TextNote { Id = 1, Text = "1 0 0" });

        Assert.Single(specific.Batches);
        Assert.Empty(_generator.Batches);
    }

    [Fact]
    public async Task IncludeVectors_IsRejected_AsTheRecordOnlyHoldsTheText()
    {
        var collection = await CreateAsync();
        await collection.UpsertAsync(new TextNote { Id = 1, Text = "1 0 0" });

        await Assert.ThrowsAsync<NotSupportedException>(() => collection.GetAsync(note => true, top: 1, new() { IncludeVectors = true }).ToListAsync().AsTask());
        await Assert.ThrowsAsync<NotSupportedException>(() => collection.GetAsync([], new() { IncludeVectors = true }).ToListAsync().AsTask());

        Assert.Null((await collection.GetAsync(1))!.Text);
    }

    [Fact]
    public async Task Upsert_DoesNotGenerateForReplacedDuplicates()
    {
        var collection = await CreateAsync();

        await collection.UpsertAsync([new TextNote { Id = 1, Text = "1 0 0" }, new TextNote { Id = 1, Text = "2 0 0" }]);

        Assert.Equal(["2 0 0"], Assert.Single(_generator.Batches));
    }

    [Fact]
    public async Task Search_WithAVector_DoesNotGenerate()
    {
        var collection = await CreateAsync();

        await collection.SearchAsync(new float[3], top: 1).ToListAsync();

        Assert.Empty(_generator.Batches);
    }

    [Fact]
    public async Task FailingGenerator_ChangesNothing()
    {
        var collection = await CreateAsync();
        await collection.UpsertAsync(new TextNote { Id = 1, Text = "1 0 0" });

        _generator.BeforeReturn = () => throw new HttpRequestException("rate limit");
        await Assert.ThrowsAsync<HttpRequestException>(() => collection.UpsertAsync([new TextNote { Id = 1, Text = "9 0 0" }, new TextNote { Id = 2, Text = "9 0 0" }]));
        await Assert.ThrowsAsync<HttpRequestException>(() => collection.SearchAsync("1 0 0", top: 1).ToListAsync().AsTask());

        var hit = Assert.Single(await collection.SearchAsync(new float[] { 1, 0, 0 }, top: 10).ToListAsync());
        Assert.Equal((1, 0d), (hit.Record.Id, hit.Score));
    }

    [Fact]
    public async Task GeneratorWithTheWrongDimensions_IsReported()
    {
        var collection = await CreateAsync();

        var exception = await Assert.ThrowsAsync<ArgumentException>(() => collection.UpsertAsync(new TextNote { Id = 1, Text = "1 2 3 4" }));

        Assert.Contains("3 dimensions, got 4", exception.Message);
        Assert.Null(await collection.GetAsync(1));
    }

    [Fact]
    public async Task GeneratorForBinaryVectors_CannotSearchFloatVectors()
    {
        using var store = new FaissVectorStore(new FaissVectorStoreOptions { EmbeddingGenerator = new ByteEmbeddingGenerator() });
        var collection = store.GetCollection<string, Note>("notes");
        await collection.EnsureCollectionExistsAsync();

        var exception = await Assert.ThrowsAsync<NotSupportedException>(() => collection.SearchAsync("text", top: 1).ToListAsync().AsTask());

        Assert.Contains("Single[]", exception.Message);
    }

    private sealed class ByteEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<byte>>
    {
        public Task<GeneratedEmbeddings<Embedding<byte>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default)
            => Task.FromResult(new GeneratedEmbeddings<Embedding<byte>>(values.Select(_ => new Embedding<byte>(new byte[3]))));

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public void Dispose()
        {
        }
    }

    [Fact]
    public async Task CancellationToken_IsPassedToTheGenerator()
    {
        var collection = await CreateAsync();
        using var cancellation = new CancellationTokenSource();

        await collection.UpsertAsync(new TextNote { Id = 1, Text = "1 0 0" }, cancellation.Token);
        Assert.Equal(cancellation.Token, _generator.LastCancellationToken);

        using var other = new CancellationTokenSource();
        await collection.SearchAsync("1 0 0", top: 1, cancellationToken: other.Token).ToListAsync();
        Assert.Equal(other.Token, _generator.LastCancellationToken);
    }

    [Fact]
    public async Task SlowGenerator_DoesNotBlockOtherOperations()
    {
        var collection = await CreateAsync();
        await collection.UpsertAsync(new TextNote { Id = 1, Text = "1 0 0" });

        var answer = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _generator.BeforeReturn = () => answer.Task;
        Task upsert = collection.UpsertAsync(new TextNote { Id = 2, Text = "2 0 0" });

        await Task.Run(async () =>
        {
            Assert.NotNull(await collection.GetAsync(1));
            Assert.Single(await collection.SearchAsync(new float[3], top: 10).ToListAsync());
            await collection.DeleteAsync(1);
        }).WaitAsync(TimeSpan.FromSeconds(30));

        Assert.False(upsert.IsCompleted);
        answer.SetResult();
        await upsert;
        Assert.Equal([2], await collection.GetAsync(note => true, top: 10).Select(note => note.Id).ToListAsync());
    }

    [Fact]
    public async Task CollectionDeletedWhileGenerating_IsReported()
    {
        var collection = await CreateAsync();
        var answer = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _generator.BeforeReturn = () => answer.Task;

        Task upsert = collection.UpsertAsync(new TextNote { Id = 1, Text = "1 0 0" });
        await collection.EnsureCollectionDeletedAsync();
        answer.SetResult();

        await Assert.ThrowsAsync<VectorStoreException>(() => upsert);
    }

    [Fact]
    public async Task Search_OnMissingCollection_DoesNotCallGenerator()
    {
        using var store = new FaissVectorStore(new FaissVectorStoreOptions { EmbeddingGenerator = _generator });
        var collection = store.GetCollection<int, TextNote>("missing");

        await Assert.ThrowsAsync<VectorStoreException>(() => collection.SearchAsync("1 0 0", top: 1).ToListAsync().AsTask());
        Assert.Empty(_generator.Batches);
    }
}
