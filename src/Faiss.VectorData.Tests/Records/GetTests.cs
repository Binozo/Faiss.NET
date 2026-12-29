using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Records;

public class GetTests
{
    private static Task<VectorStoreCollection<string, Note>> CreateAsync() => Note.CreateCollectionAsync(
        new Note { Id = "a", Title = "x", Rank = 2, Vector = [1, 1, 1] },
        new Note { Id = "b", Title = "y", Rank = 1, Vector = [2, 2, 2] },
        new Note { Id = "c", Title = null, Rank = 2, Vector = [3, 3, 3] },
        new Note { Id = "d", Title = "x", Rank = 3, Vector = [4, 4, 4] });

    [Fact]
    public async Task GetByFilter_SortsByEveryGivenProperty()
    {
        var collection = await CreateAsync();

        Assert.Equal("bcad", await IdsAsync(order => order.Ascending(note => note.Rank).Descending(note => note.Id)));
        Assert.Equal("dacb", await IdsAsync(order => order.Descending(note => note.Rank).Ascending(note => note.Id)));
        Assert.Equal("cadb", await IdsAsync(order => order.Ascending(note => note.Title).Ascending(note => note.Id)));
        Assert.Equal("bdac", await IdsAsync(order => order.Descending(note => note.Title).Descending(note => note.Id)));

        async Task<string> IdsAsync(Func<FilteredRecordRetrievalOptions<Note>.OrderByDefinition, FilteredRecordRetrievalOptions<Note>.OrderByDefinition> orderBy)
            => string.Concat(await collection.GetAsync(note => true, top: 10, new() { OrderBy = orderBy }).Select(note => note.Id).ToListAsync());
    }

    [Fact]
    public async Task GetByFilter_AppliesSkipAndTopAfterFilteringAndSorting()
    {
        var collection = await CreateAsync();

        var page = await collection.GetAsync(note => note.Rank >= 2, top: 1, new() { Skip = 1, OrderBy = order => order.Descending(note => note.Id) }).ToListAsync();
        Assert.Equal("c", Assert.Single(page).Id);

        Assert.Empty(await collection.GetAsync(note => true, top: 10, new() { Skip = 4 }).ToListAsync());
        Assert.Equal(4, await collection.GetAsync(note => true, top: int.MaxValue).CountAsync());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Vectors_AreOnlyIncludedOnRequest(bool includeVectors)
    {
        var collection = await CreateAsync();
        float[] expected = includeVectors ? [2, 2, 2] : [0, 0, 0];

        Assert.Equal(expected, (await collection.GetAsync("b", new() { IncludeVectors = includeVectors }))!.Vector);
        Assert.Equal(expected, (await collection.GetAsync(["b"], new() { IncludeVectors = includeVectors }).SingleAsync()).Vector);
        Assert.Equal(expected, (await collection.GetAsync(note => note.Id == "b", top: 1, new() { IncludeVectors = includeVectors }).SingleAsync()).Vector);
        Assert.Equal(expected, (await collection.SearchAsync(new float[] { 2, 2, 2 }, top: 1, new() { IncludeVectors = includeVectors }).SingleAsync()).Record.Vector);
    }

    [Fact]
    public async Task NullableVectors_AreSupported()
    {
        using var store = new FaissVectorStore();
        var floats = store.GetCollection<int, NullableItem<float>>("floats", Definitions.Item<ReadOnlyMemory<float>?>(dimensions: 2));
        var bytes = store.GetCollection<int, NullableItem<byte>>("bytes", Definitions.Item<ReadOnlyMemory<byte>?>(dimensions: 2));
        await floats.EnsureCollectionExistsAsync();
        await bytes.EnsureCollectionExistsAsync();

        await floats.UpsertAsync(new NullableItem<float> { Id = 1, Vector = new float[] { 1, 2 } });
        await bytes.UpsertAsync(new NullableItem<byte> { Id = 1, Vector = new byte[] { 1, 2 } });

        Assert.Equal(new float[] { 1, 2 }, (await floats.GetAsync(1, new() { IncludeVectors = true }))!.Vector!.Value.ToArray());
        Assert.Equal(new byte[] { 1, 2 }, (await bytes.GetAsync(1, new() { IncludeVectors = true }))!.Vector!.Value.ToArray());
        Assert.Null((await floats.GetAsync(1))!.Vector);
        await Assert.ThrowsAsync<ArgumentException>(() => floats.UpsertAsync(new NullableItem<float> { Id = 2, Vector = null }));
    }

    private sealed class NullableItem<T>
    {
        public int Id { get; set; }
        public int Tag { get; set; }
        public ReadOnlyMemory<T>? Vector { get; set; }
    }

    [Fact]
    public async Task GetByKeys_SkipsUnknownKeysAndKeepsTheOrder()
    {
        var collection = await CreateAsync();

        Assert.Null(await collection.GetAsync("missing"));
        Assert.Equal(["d", "a"], await collection.GetAsync(["d", "missing", "a"]).Select(note => note.Id).ToListAsync());
        Assert.Empty(await collection.GetAsync([]).ToListAsync());
    }

    [Fact]
    public async Task GetByFilter_WithEmptyOrderBy_UsesDefaultInsertionOrder()
    {
        var collection = await CreateAsync();

        var ids = await collection.GetAsync(note => true, top: 10, new() { OrderBy = order => order }).Select(note => note.Id).ToListAsync();

        Assert.Equal(["a", "b", "c", "d"], ids);
    }
}
