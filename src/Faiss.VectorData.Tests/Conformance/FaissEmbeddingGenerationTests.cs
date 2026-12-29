using Faiss.VectorData.Tests.Conformance.Support;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using VectorData.ConformanceTests;
using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance;

public class FaissEmbeddingGenerationTests(FaissEmbeddingGenerationTests.StringVectorFixture stringVectorFixture, FaissEmbeddingGenerationTests.RomOfFloatVectorFixture romOfFloatVectorFixture)
    : EmbeddingGenerationTests<int>(stringVectorFixture, romOfFloatVectorFixture), IClassFixture<FaissEmbeddingGenerationTests.StringVectorFixture>, IClassFixture<FaissEmbeddingGenerationTests.RomOfFloatVectorFixture>
{
    // The suite expects a store from DI to find data written by another store. An in-process store starts empty, so these two seed it first.
    public override async Task SearchAsync_with_store_dependency_injection()
    {
        await using var provider = new ServiceCollection()
            .AddSingleton<IEmbeddingGenerator>(new FakeEmbeddingGenerator(replaceLast: 1))
            .AddFaissVectorStore()
            .BuildServiceProvider();

        // No generator in the definition, otherwise it would win over the one from DI
        var definition = stringVectorFixture.CreateRecordDefinition();
        definition.EmbeddingGenerator = null;

        var collection = provider.GetRequiredService<VectorStore>().GetCollection<int, Record>("fromStore", definition);
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync([new Record { Key = 1, Embedding = "[1, 1, 0]", Text = "match" }, new Record { Key = 2, Embedding = "[-5, 0, 0]", Text = "other" }]);

        var result = await collection.SearchAsync("[1, 1, 7]", top: 1).SingleAsync();

        Assert.Equal("match", result.Record.Text);
        Assert.Equal(1, result.Score!.Value, 1e-5);
    }

    public override async Task SearchAsync_with_collection_dependency_injection()
    {
        await using var provider = new ServiceCollection()
            .AddSingleton<IEmbeddingGenerator>(new FakeEmbeddingGenerator(replaceLast: 1))
            .AddFaissVectorStore()
            .AddFaissCollection<int, RecordWithAttributes>("fromCollection")
            .BuildServiceProvider();

        var collection = provider.GetRequiredService<VectorStoreCollection<int, RecordWithAttributes>>();
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync([new RecordWithAttributes { Key = 1, Embedding = "[1, 1, 0]", Text = "match" }, new RecordWithAttributes { Key = 2, Embedding = "[-5, 0, 0]", Text = "other" }]);

        var result = await collection.SearchAsync("[1, 1, 7]", top: 1).SingleAsync();

        Assert.Equal("match", result.Record.Text);
        Assert.Equal(1, result.Score!.Value, 1e-5);
    }

    public new class StringVectorFixture : EmbeddingGenerationTests<int>.StringVectorFixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;

        public override VectorStore CreateVectorStore(IEmbeddingGenerator? embeddingGenerator = null)
            => new SharedVectorStore((FaissVectorStore)TestStore.DefaultVectorStore, embeddingGenerator);

        public override Func<IServiceCollection, IServiceCollection>[] DependencyInjectionStoreRegistrationDelegates => [];
        public override Func<IServiceCollection, IServiceCollection>[] DependencyInjectionCollectionRegistrationDelegates => [];
    }

    public new class RomOfFloatVectorFixture : EmbeddingGenerationTests<int>.RomOfFloatVectorFixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;

        public override VectorStore CreateVectorStore(IEmbeddingGenerator? embeddingGenerator = null)
            => new SharedVectorStore((FaissVectorStore)TestStore.DefaultVectorStore, embeddingGenerator);

        public override Func<IServiceCollection, IServiceCollection>[] DependencyInjectionStoreRegistrationDelegates => [];
        public override Func<IServiceCollection, IServiceCollection>[] DependencyInjectionCollectionRegistrationDelegates => [];
    }

    /// <summary>The suite creates several stores over the same data, which only differ in their generator.</summary>
    private sealed class SharedVectorStore(FaissVectorStore store, IEmbeddingGenerator? generator) : VectorStore
    {
        public override VectorStoreCollection<TKey, TRecord> GetCollection<TKey, TRecord>(string name, VectorStoreCollectionDefinition? definition = null)
            => new FaissCollection<TKey, TRecord>(store, name, new FaissCollectionOptions { Definition = definition, EmbeddingGenerator = generator });

        public override VectorStoreCollection<object, Dictionary<string, object?>> GetDynamicCollection(string name, VectorStoreCollectionDefinition definition)
            => new FaissCollection<object, Dictionary<string, object?>>(store, name, new FaissCollectionOptions { Definition = definition, EmbeddingGenerator = generator });

        public override IAsyncEnumerable<string> ListCollectionNamesAsync(CancellationToken cancellationToken = default) => store.ListCollectionNamesAsync(cancellationToken);
        public override Task<bool> CollectionExistsAsync(string name, CancellationToken cancellationToken = default) => store.CollectionExistsAsync(name, cancellationToken);
        public override Task EnsureCollectionDeletedAsync(string name, CancellationToken cancellationToken = default) => store.EnsureCollectionDeletedAsync(name, cancellationToken);
        public override object? GetService(Type serviceType, object? serviceKey = null) => store.GetService(serviceType, serviceKey);
    }
}
