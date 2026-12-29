using Faiss.VectorData.Tests.Infrastructure;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;

namespace Faiss.VectorData.Tests.Contracts;

public class DependencyInjectionTests
{
    [Fact]
    public async Task StoreAndCollections_ShareTheirData()
    {
        await using var provider = new ServiceCollection().AddFaissVectorStore().AddFaissCollection<string, Note>("notes").BuildServiceProvider();

        var collection = provider.GetRequiredService<VectorStoreCollection<string, Note>>();
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync(new Note { Id = "a", Rank = 4 });

        Assert.Equal(4, (await provider.GetRequiredService<VectorStore>().GetCollection<string, Note>("notes").GetAsync("a"))!.Rank);
        Assert.Same(collection, provider.GetRequiredService<IVectorSearchable<Note>>());
    }

    [Fact]
    public async Task KeyedStores_AreSeparate()
    {
        await using var provider = new ServiceCollection()
            .AddFaissVectorStore(serviceId: "one").AddFaissCollection<string, Note>("notes", serviceId: "one")
            .AddFaissVectorStore(serviceId: "two").AddFaissCollection<string, Note>("notes", serviceId: "two")
            .BuildServiceProvider();

        await provider.GetRequiredKeyedService<VectorStoreCollection<string, Note>>("one").EnsureCollectionExistsAsync();

        Assert.True(await provider.GetRequiredKeyedService<VectorStore>("one").CollectionExistsAsync("notes"));
        Assert.False(await provider.GetRequiredKeyedService<VectorStore>("two").CollectionExistsAsync("notes"));
        Assert.Null(provider.GetService<VectorStore>());
    }

    [Fact]
    public async Task Generator_ComesFromTheMostSpecificPlace()
    {
        static TextEmbeddingGenerator Generator(float offset) => new() { Offset = offset };

        Assert.Equal(1, await OffsetAsync(services => services.AddSingleton<IEmbeddingGenerator>(Generator(1)).AddFaissVectorStore()));
        Assert.Equal(2, await OffsetAsync(services => services.AddSingleton<IEmbeddingGenerator>(Generator(1)).AddSingleton(new FaissVectorStoreOptions { EmbeddingGenerator = Generator(2) }).AddFaissVectorStore()));
        Assert.Equal(3, await OffsetAsync(services => services.AddSingleton<IEmbeddingGenerator>(Generator(1)).AddSingleton(new FaissVectorStoreOptions { EmbeddingGenerator = Generator(2) }).AddFaissVectorStore(new FaissVectorStoreOptions { EmbeddingGenerator = Generator(3) })));

        // Options without a generator must not hide the one from DI
        Assert.Equal(1, await OffsetAsync(services => services.AddSingleton<IEmbeddingGenerator>(Generator(1)).AddFaissVectorStore(new FaissVectorStoreOptions())));
        Assert.Equal(1, await OffsetAsync(services => services.AddSingleton<IEmbeddingGenerator>(Generator(1)).AddSingleton(new FaissVectorStoreOptions()).AddFaissVectorStore()));

        static async Task<double> OffsetAsync(Action<IServiceCollection> register)
        {
            var services = new ServiceCollection();
            register(services);
            await using var provider = services.BuildServiceProvider();

            var collection = provider.GetRequiredService<VectorStore>().GetCollection<int, TextNote>("notes");
            await collection.EnsureCollectionExistsAsync();
            await collection.UpsertAsync(new TextNote { Id = 1, Text = "0 0 0" });

            // The squared distance to the origin is 3 * offset²
            return Math.Sqrt((await collection.SearchAsync(new float[3], top: 1).SingleAsync()).Score!.Value / 3);
        }
    }

    /// <summary>With scoped services, a generator must not be carried over from one scope to the next through the shared options.</summary>
    [Fact]
    public async Task Generator_IsResolvedForEveryScope()
    {
        int created = 0;
        var options = new FaissVectorStoreOptions();
        await using var provider = new ServiceCollection()
            .AddScoped<IEmbeddingGenerator>(_ => new TextEmbeddingGenerator { Offset = ++created })
            .AddFaissVectorStore(options, lifetime: ServiceLifetime.Scoped)
            .BuildServiceProvider(validateScopes: true);

        foreach (int offset in new[] { 1, 2 })
        {
            await using var scope = provider.CreateAsyncScope();
            var collection = scope.ServiceProvider.GetRequiredService<VectorStore>().GetCollection<int, TextNote>("notes");
            await collection.EnsureCollectionExistsAsync();
            await collection.UpsertAsync(new TextNote { Id = 1, Text = "0 0 0" });

            Assert.Equal(3 * offset * offset, (await collection.SearchAsync(new float[3], top: 1).SingleAsync()).Score);
        }

        Assert.Null(options.EmbeddingGenerator);
    }

    public static TheoryData<FaissCollectionOptions?, int> CollectionOptions => new()
    {
        { null, 1 },
        { new FaissCollectionOptions(), 1 },
        { new FaissCollectionOptions { EmbeddingGenerator = new TextEmbeddingGenerator { Offset = 2 } }, 2 },
    };

    [Theory]
    [MemberData(nameof(CollectionOptions), DisableDiscoveryEnumeration = true)]
    public async Task Collection_UsesItsOwnOptionsOrTheGeneratorFromDI(FaissCollectionOptions? options, int expectedOffset)
    {
        await using var provider = new ServiceCollection()
            .AddSingleton<IEmbeddingGenerator>(new TextEmbeddingGenerator { Offset = 1 })
            .AddFaissVectorStore(new FaissVectorStoreOptions())
            .AddFaissCollection<int, TextNote>("notes", options)
            .BuildServiceProvider();

        var collection = provider.GetRequiredService<VectorStoreCollection<int, TextNote>>();
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync(new TextNote { Id = 1, Text = "0 0 0" });

        float offset = expectedOffset;
        Assert.Equal(0, (await collection.SearchAsync(new[] { offset, offset, offset }, top: 1).SingleAsync()).Score);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Collection_PrefersStoreGeneratorOverGlobalDI(bool passEmptyOptions)
    {
        FaissCollectionOptions? options = passEmptyOptions ? new FaissCollectionOptions() : null;
        await using var provider = new ServiceCollection()
            .AddSingleton<IEmbeddingGenerator>(new TextEmbeddingGenerator { Offset = 1 })
            .AddFaissVectorStore(new FaissVectorStoreOptions { EmbeddingGenerator = new TextEmbeddingGenerator { Offset = 2 } })
            .AddFaissCollection<int, TextNote>("notes", options)
            .BuildServiceProvider();

        var collection = provider.GetRequiredService<VectorStoreCollection<int, TextNote>>();
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync(new TextNote { Id = 1, Text = "0 0 0" });

        Assert.Equal(0, (await collection.SearchAsync(new float[] { 2, 2, 2 }, top: 1).SingleAsync()).Score);
        Assert.Null(options?.EmbeddingGenerator);
    }

    [Fact]
    public async Task ScopedCollection_DoesNotMutateSharedOptions()
    {
        int created = 0;
        var options = new FaissCollectionOptions();
        await using var provider = new ServiceCollection()
            .AddScoped<IEmbeddingGenerator>(_ => new TextEmbeddingGenerator { Offset = ++created })
            .AddFaissVectorStore(lifetime: ServiceLifetime.Scoped)
            .AddFaissCollection<int, TextNote>("notes", options, lifetime: ServiceLifetime.Scoped)
            .BuildServiceProvider(validateScopes: true);

        foreach (int offset in new[] { 1, 2 })
        {
            await using var scope = provider.CreateAsyncScope();
            var collection = scope.ServiceProvider.GetRequiredService<VectorStoreCollection<int, TextNote>>();
            await collection.EnsureCollectionExistsAsync();
            await collection.UpsertAsync(new TextNote { Id = 1, Text = "0 0 0" });

            Assert.Equal(3 * offset * offset, (await collection.SearchAsync(new float[3], top: 1).SingleAsync()).Score);
        }

        Assert.Null(options.EmbeddingGenerator);
    }

    [Fact]
    public async Task CollectionWithoutStore_FailsWhenItIsResolved()
    {
        await using var provider = new ServiceCollection().AddFaissCollection<string, Note>("notes").BuildServiceProvider();

        Assert.Throws<InvalidOperationException>(() => provider.GetRequiredService<VectorStoreCollection<string, Note>>());
    }

    [Fact]
    public async Task DisposingTheProvider_DisposesTheStore()
    {
        var provider = new ServiceCollection().AddFaissVectorStore().BuildServiceProvider();
        var store = provider.GetRequiredService<VectorStore>();
        await store.GetCollection<string, Note>("notes").EnsureCollectionExistsAsync();

        await provider.DisposeAsync();

        Assert.Empty(await store.ListCollectionNamesAsync().ToListAsync());
    }
}
