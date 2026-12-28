namespace Faiss.VectorData.Tests.Infrastructure;

/// <param name="Vector">float[] or byte[]</param>
public sealed record Entry(int Id, int Tag, Array Vector);

public sealed record Hit(int Id, int Tag, double Score);

public sealed class Item<TVector>
{
    public int Id { get; set; }
    public int Tag { get; set; }
    public TVector Vector { get; set; } = default!;
}

public abstract class TestCollection(string kind, string distance, int dimensions) : IDisposable
{
    public const int DefaultDimensions = 8;

    public string Kind { get; } = kind;
    public string Distance { get; } = distance;
    public int Dimensions { get; } = dimensions;

    public double Tolerance => Distance is DistanceFunction.CosineSimilarity or DistanceFunction.CosineDistance
        ? Kind == IndexKind.QuantizedFlat ? 2e-3 : 1e-5
        : 1e-4;

    /// <remarks>Collections of the same store share their data. By default, the collection gets a store of its own.</remarks>
    public static TestCollection Create(string kind, string distance, int dimensions = DefaultDimensions, FaissVectorStore? store = null, int? batchSize = null, double? ivfSearchRatio = null, int? hnswEfSearch = null, Action? onBeforeTraining = null, Action? onIndexTrained = null)
    {
        var options = new FaissCollectionOptions { IvfTrainingThreshold = IndexCases.IvfTrainingThreshold, OnBeforeTraining = onBeforeTraining, OnIndexTrained = onIndexTrained };
        if (batchSize is not null)
            options.BatchSize = batchSize.Value;
        if (ivfSearchRatio is not null)
            options.IvfSearchRatio = ivfSearchRatio.Value;
        if (hnswEfSearch is not null)
            options.HnswEfSearch = hnswEfSearch.Value;

        return distance == DistanceFunction.HammingDistance
            ? new TestCollection<byte[]>(kind, distance, dimensions, store, options)
            : new TestCollection<float[]>(kind, distance, dimensions, store, options);
    }

    public static async Task<TestCollection> CreateWithAsync(string kind, string distance, IEnumerable<Entry> entries, int dimensions = DefaultDimensions)
    {
        var collection = Create(kind, distance, dimensions);
        await collection.EnsureExistsAsync();
        await collection.UpsertAsync(entries);
        await collection.Training;
        return collection;
    }

    public abstract Task Training { get; }

    public abstract Task EnsureExistsAsync();

    public abstract Task EnsureDeletedAsync();

    public abstract Task UpsertAsync(IEnumerable<Entry> entries);

    public abstract Task DeleteAsync(params int[] ids);

    public abstract Task<Entry?> GetAsync(int id);

    public abstract Task<List<int>> GetIdsAsync(int? tag = null);

    public abstract Task<List<Hit>> SearchAsync(Array query, int top, int skip = 0, int? tag = null, double? threshold = null);

    public abstract void Dispose();

    public void AssertCorrect(IReadOnlyCollection<Entry> entries, List<Hit> hits, bool exact, Array query, int top, int skip = 0, int? tag = null, double? threshold = null)
    {
        var candidates = entries.Where(entry => tag is null || entry.Tag == tag).ToDictionary(entry => entry.Id);

        Assert.Equal(hits.Count, hits.DistinctBy(hit => hit.Id).Count());

        foreach (var hit in hits)
        {
            Assert.True(candidates.TryGetValue(hit.Id, out var entry), $"Record {hit.Id} was deleted, never existed or does not match the filter.");
            Assert.Equal(entry.Tag, hit.Tag);
            AssertScore(Oracle.Score(Distance, query, entry.Vector), hit.Score, $"record {hit.Id}");
        }

        for (int i = 1; i < hits.Count; i++)
            Assert.True(Oracle.IsAtLeast(Distance, hits[i - 1].Score, hits[i].Score), $"Hits {i - 1} and {i} are in the wrong order: {hits[i - 1].Score}, {hits[i].Score}.");

        double[] ranked = Oracle.RankedScores(Distance, query, candidates.Values);

        if (threshold is null)
        {
            Assert.Equal(Expected(ranked.Length), hits.Count);
        }
        else
        {
            Assert.All(hits, hit => Assert.True(Oracle.IsAtLeast(Distance, hit.Score, threshold.Value), $"Score {hit.Score} does not pass the threshold {threshold}."));

            // A score right at the threshold may land on either side of it
            if (exact)
                Assert.InRange(hits.Count,
                    Expected(ranked.Count(score => Oracle.IsAtLeast(Distance, score, threshold.Value, -Tolerance))),
                    Expected(ranked.Count(score => Oracle.IsAtLeast(Distance, score, threshold.Value, Tolerance))));
        }

        if (exact)
            for (int i = 0; i < hits.Count; i++)
                AssertScore(ranked[skip + i], hits[i].Score, $"rank {skip + i}");

        int Expected(int matches) => Math.Clamp(matches - skip, 0, top);
    }

    private void AssertScore(double expected, double actual, string what)
        => Assert.True(Math.Abs(expected - actual) <= Tolerance * Math.Max(1, Math.Abs(expected)), $"Wrong score for {what}: expected {expected}, got {actual}.");
}

internal sealed class TestCollection<TVector> : TestCollection where TVector : class
{
    private readonly FaissVectorStore _store;
    private readonly bool _ownsStore;
    private readonly FaissCollection<int, Item<TVector>> _collection;

    public TestCollection(string kind, string distance, int dimensions, FaissVectorStore? store, FaissCollectionOptions options) : base(kind, distance, dimensions)
    {
        _ownsStore = store is null;
        _store = store ?? new FaissVectorStore();

        options.Definition = Definitions.Item<TVector>(kind, distance, dimensions);
        _collection = new FaissCollection<int, Item<TVector>>(_store, "items", options);
    }

    public override Task Training => _collection.Training;

    public override Task EnsureExistsAsync() => _collection.EnsureCollectionExistsAsync();

    public override Task EnsureDeletedAsync() => _collection.EnsureCollectionDeletedAsync();

    public override Task UpsertAsync(IEnumerable<Entry> entries)
        => _collection.UpsertAsync(entries.Select(entry => new Item<TVector> { Id = entry.Id, Tag = entry.Tag, Vector = (TVector)(object)entry.Vector }));

    public override Task DeleteAsync(params int[] ids) => _collection.DeleteAsync(ids);

    public override async Task<Entry?> GetAsync(int id)
        => await _collection.GetAsync(id, new() { IncludeVectors = true }) is { } item ? new Entry(item.Id, item.Tag, (Array)(object)item.Vector) : null;

    public override async Task<List<int>> GetIdsAsync(int? tag = null)
        => await _collection.GetAsync(item => tag == null || item.Tag == tag, int.MaxValue).Select(item => item.Id).ToListAsync();

    public override async Task<List<Hit>> SearchAsync(Array query, int top, int skip = 0, int? tag = null, double? threshold = null)
    {
        var options = new VectorSearchOptions<Item<TVector>> { Skip = skip, ScoreThreshold = threshold };
        if (tag is not null)
            options.Filter = item => item.Tag == tag;

        return await _collection.SearchAsync((TVector)(object)query, top, options).Select(result => new Hit(result.Record.Id, result.Record.Tag, result.Score!.Value)).ToListAsync();
    }

    public override void Dispose()
    {
        if (_ownsStore)
            _store.Dispose();
    }
}

public static class Definitions
{
    public static VectorStoreCollectionDefinition Item<TVector>(string? kind = null, string? distance = null, int dimensions = TestCollection.DefaultDimensions) => new()
    {
        Properties =
        [
            new VectorStoreKeyProperty("Id", typeof(int)),
            new VectorStoreDataProperty("Tag", typeof(int)),
            new VectorStoreVectorProperty("Vector", typeof(TVector), dimensions) { IndexKind = kind, DistanceFunction = distance },
        ],
    };
}
