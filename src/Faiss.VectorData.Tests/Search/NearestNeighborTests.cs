using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Search;

/// <summary>Runs against every index kind and distance function and compares with the brute force <see cref="Oracle"/>.</summary>
public class NearestNeighborTests
{
    [Theory]
    [InlineData(null)]
    [InlineData(IndexKind.Flat)]
    [InlineData(IndexKind.QuantizedFlat)]
    [InlineData(IndexKind.Hnsw)]
    [InlineData(IndexKind.IvfFlat)]
    public async Task FloatVectors_UseCosineSimilarityByDefault(string? kind)
    {
        using var store = new FaissVectorStore();
        var collection = store.GetCollection<int, Item<float[]>>("c", Definitions.Item<float[]>(kind, distance: null, dimensions: 2));
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync([
            new Item<float[]> { Id = 1, Vector = [3, 0] },
            new Item<float[]> { Id = 2, Vector = [0, 1] },
            new Item<float[]> { Id = 3, Vector = [-1, 0] },
        ]);

        var hits = await collection.SearchAsync(new float[] { 1, 0 }, top: 3).ToListAsync();

        Assert.Equal([(1, 1), (2, 0), (3, -1)], hits.Select(hit => (hit.Record.Id, Math.Round(hit.Score!.Value, 3))));
    }
    private const int Count = 300;

    private static Entry[] CreateEntries(string distance, int seed = 1, int count = Count)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, count).Select(id => new Entry(id, Tag: id % 7, TestVectors.Grid(random, distance, TestCollection.DefaultDimensions))).ToArray();
    }

    private static Array[] CreateQueries(string distance) => CreateEntries(distance, seed: 2, count: 10).Select(entry => entry.Vector).ToArray();

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_ReturnsTheClosestRecords(string kind, string distance)
    {
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        foreach (Array query in CreateQueries(distance))
        {
            var hits = await collection.SearchAsync(query, top: 10);
            collection.AssertCorrect(entries, hits, exact: kind != IndexKind.Hnsw, query, top: 10);
        }
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_ForMoreThanThereIs_ReturnsEveryRecordOnce(string kind, string distance)
    {
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);
        Array query = CreateQueries(distance)[0];

        foreach (int top in new[] { Count, Count + 1, int.MaxValue })
            collection.AssertCorrect(entries, await collection.SearchAsync(query, top), exact: true, query, top);
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_WithFilter_OnlyRanksMatchingRecords(string kind, string distance)
    {
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        foreach (Array query in CreateQueries(distance))
        {
            var hits = await collection.SearchAsync(query, top: 10, tag: 3);
            collection.AssertCorrect(entries, hits, exact: kind != IndexKind.Hnsw, query, top: 10, tag: 3);
        }

        Assert.Empty(await collection.SearchAsync(CreateQueries(distance)[0], top: 10, tag: 99));
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_PageByPage_VisitsEveryRecordOnce(string kind, string distance)
    {
        const int pageSize = 70;
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);
        Array query = CreateQueries(distance)[0];

        List<Hit> hits = [];
        for (int skip = 0; skip < Count; skip += pageSize)
        {
            var page = await collection.SearchAsync(query, pageSize, skip);
            Assert.Equal(Math.Min(pageSize, Count - skip), page.Count);
            hits.AddRange(page);
        }

        // How ties are split between two pages is up to the index, so only exact kinds guarantee no overlap
        if (IndexCases.IsExact(kind))
            Assert.Equal(Oracle.RankedScores(distance, query, entries), hits.Select(hit => hit.Score), (expected, actual) => Math.Abs(expected - actual) <= collection.Tolerance * Math.Max(1, Math.Abs(expected)));

        Assert.Empty(await collection.SearchAsync(query, pageSize, skip: Count));
        Assert.Empty(await collection.SearchAsync(query, int.MaxValue, skip: int.MaxValue));
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_WithScoreThreshold_CutsOffWorseRecords(string kind, string distance)
    {
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);
        Array query = CreateQueries(distance)[0];
        double[] ranked = Oracle.RankedScores(distance, query, entries);

        foreach (int rank in new[] { 0, 20, Count - 1 })
        {
            var hits = await collection.SearchAsync(query, Count, threshold: ranked[rank]);
            collection.AssertCorrect(entries, hits, exact: true, query, Count, threshold: ranked[rank]);

            hits = await collection.SearchAsync(query, Count, skip: 5, threshold: ranked[rank]);
            collection.AssertCorrect(entries, hits, exact: true, query, Count, skip: 5, threshold: ranked[rank]);
        }

        double unreachable = Oracle.HigherIsBetter(distance) ? ranked[0] + 1 : ranked[0] - 1;
        Assert.Empty(await collection.SearchAsync(query, Count, threshold: unreachable));
    }

    [Theory]
    [InlineData(DistanceFunction.EuclideanSquaredDistance, 4, new[] { 0, 1, 2 })]
    [InlineData(DistanceFunction.DotProductSimilarity, 2, new[] { 3, 2 })]
    public async Task Search_WithScoreThreshold_IncludesRecordsRightAtTheThreshold(string distance, double threshold, int[] expected)
    {
        var entries = Enumerable.Range(0, 4).Select(id => new Entry(id, 0, new float[] { id }));
        using var collection = await TestCollection.CreateWithAsync(IndexKind.Flat, distance, entries, dimensions: 1);
        float query = distance == DistanceFunction.DotProductSimilarity ? 1 : 0;

        var hits = await collection.SearchAsync(new[] { query }, top: 10, threshold: threshold);

        Assert.Equal(expected, hits.Select(hit => hit.Id));
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_AfterReplacingAndDeleting_IgnoresOldVectors(string kind, string distance)
    {
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        Entry[] replaced = CreateEntries(distance, seed: 3, count: 100);
        await collection.UpsertAsync(replaced);
        await collection.DeleteAsync(Enumerable.Range(50, 100).ToArray());

        Entry[] remaining = [.. replaced[..50], .. entries[150..]];
        foreach (Array query in CreateQueries(distance))
            collection.AssertCorrect(remaining, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_AfterDeletingEverything_StartsOver(string kind, string distance)
    {
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);
        Array query = CreateQueries(distance)[0];

        await collection.DeleteAsync(entries.Select(entry => entry.Id).ToArray());
        Assert.Empty(await collection.SearchAsync(query, top: 10));

        await collection.UpsertAsync(entries[..3]);
        collection.AssertCorrect(entries[..3], await collection.SearchAsync(query, top: 10), exact: true, query, top: 10);
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Search_OnEmptyCollection_ReturnsNothing(string kind, string distance)
    {
        using var collection = await TestCollection.CreateWithAsync(kind, distance, []);

        Assert.Empty(await collection.SearchAsync(CreateQueries(distance)[0], top: 10));
        Assert.Empty(await collection.SearchAsync(CreateQueries(distance)[0], top: 10, tag: 1));
    }

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Get_ReturnsTheOriginalVector(string kind, string distance)
    {
        var entries = CreateEntries(distance);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        foreach (var entry in entries)
            Assert.Equal(entry.Vector, (await collection.GetAsync(entry.Id))!.Vector);
    }

    [Theory]
    [InlineData(IndexKind.Flat)]
    [InlineData(IndexKind.QuantizedFlat)]
    [InlineData(IndexKind.Hnsw)]
    [InlineData(IndexKind.IvfFlat)]
    public async Task Search_WithCosine_ToleratesZeroVectors(string kind)
    {
        Entry[] entries = [new(1, 0, new float[8]), new(2, 0, new float[] { 1, 0, 0, 0, 0, 0, 0, 0 }), new(3, 0, new float[] { -1, 0, 0, 0, 0, 0, 0, 0 })];
        using var collection = await TestCollection.CreateWithAsync(kind, DistanceFunction.CosineSimilarity, entries);

        var hits = await collection.SearchAsync(entries[1].Vector, top: 3);
        Assert.Equal([(2, 1), (1, 0), (3, -1)], hits.Select(hit => (hit.Id, (int)Math.Round(hit.Score))));

        Assert.All(await collection.SearchAsync(new float[8], top: 3), hit => Assert.Equal(0, hit.Score));
    }

    [Fact]
    public async Task Search_WithHugeTop_DoesNotOverflowTheStack()
        => await Isolated.RunAsync(this, async () =>
        {
            var entries = Enumerable.Range(0, 1_000_000).Select(id => new Entry(id, 0, new float[] { id, 0 }));
            using var collection = await TestCollection.CreateWithAsync(IndexKind.Flat, DistanceFunction.EuclideanSquaredDistance, entries, dimensions: 2);

            Assert.Equal(1_000_000, (await collection.SearchAsync(new float[2], top: 1_000_000)).Count);
        });
}
