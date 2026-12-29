using Faiss.Exceptions;
using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Schema;

public class SchemaValidationTests
{
    private static VectorStoreKeyProperty Key(Type? type = null) => new("Id", type ?? typeof(int));

    private static VectorStoreVectorProperty Vector(string name = "Vector", Type? type = null, string? kind = null, string? distance = null)
        => new(name, type ?? typeof(ReadOnlyMemory<float>), 4) { IndexKind = kind, DistanceFunction = distance };

    private static VectorStoreCollection<object, Dictionary<string, object?>> Create(params VectorStoreProperty[] properties)
        => new FaissVectorStore().GetDynamicCollection("c", new VectorStoreCollectionDefinition { Properties = [.. properties] });

    [Fact]
    public void ExactlyOneVectorIsRequired()
    {
        Assert.Contains("vector", Assert.Throws<NotSupportedException>(() => Create(Key())).Message);
        Assert.Contains("vector", Assert.Throws<NotSupportedException>(() => Create(Key(), Vector("A"), Vector("B"))).Message);
    }

    [Theory]
    [InlineData(typeof(short))]
    [InlineData(typeof(double))]
    [InlineData(typeof(DateTime))]
    public void UnsupportedKeyType_IsRejected(Type type)
        => Assert.Contains(type.Name, Assert.Throws<NotSupportedException>(() => Create(Key(type), Vector())).Message);

    [Theory]
    [InlineData(typeof(object))]
    [InlineData(typeof(TimeSpan))]
    [InlineData(typeof(int[]))]
    [InlineData(typeof(Dictionary<string, string>))]
    public void UnsupportedDataType_IsRejected(Type type)
        => Assert.Contains("Data", Assert.Throws<NotSupportedException>(() => Create(Key(), new VectorStoreDataProperty("Data", type), Vector())).Message);

    [Theory]
    [InlineData(typeof(double[]))]
    [InlineData(typeof(ReadOnlyMemory<Half>))]
    [InlineData(typeof(string))]
    public void UnsupportedVectorType_IsRejected(Type type)
        => Assert.Contains("Vector", Assert.Throws<InvalidOperationException>(() => Create(Key(), Vector(type: type))).Message);

    [Fact]
    public void HammingDistance_AndByteVectors_RequireEachOther()
    {
        Assert.Contains("byte", Assert.Throws<NotSupportedException>(() => Create(Key(), Vector(type: typeof(float[]), distance: DistanceFunction.HammingDistance))).Message);
        Assert.Contains("float", Assert.Throws<NotSupportedException>(() => Create(Key(), Vector(type: typeof(byte[]), distance: DistanceFunction.CosineSimilarity))).Message);
    }

    [Fact]
    public async Task UnsupportedIndexKind_IsRejected()
    {
        foreach (string distance in IndexCases.FloatDistances)
        {
            var kinds = IndexCases.Kinds.Append(IndexKind.DiskAnn).Append(IndexKind.Dynamic).Append("made up").Where(kind => !IndexCases.Kinds.Contains(kind) || !IndexCases.IsSupported(kind, distance));

            foreach (string kind in kinds)
            {
                var collection = Create(Key(), Vector(kind: kind, distance: distance));

                var exception = await Assert.ThrowsAsync<NotSupportedException>(() => collection.EnsureCollectionExistsAsync());

                Assert.Contains(kind, exception.Message);
                Assert.False(await collection.CollectionExistsAsync());
            }
        }

        foreach (string kind in new[] { IndexKind.QuantizedFlat, IndexKind.DiskAnn, IndexKind.Dynamic })
        {
            var collection = Create(Key(), Vector(type: typeof(byte[]), kind: kind, distance: DistanceFunction.HammingDistance));

            var exception = await Assert.ThrowsAsync<NotSupportedException>(() => collection.EnsureCollectionExistsAsync());

            Assert.Contains(kind, exception.Message);
            Assert.False(await collection.CollectionExistsAsync());
        }
    }

    [Fact]
    public void DynamicRecords_RequireADynamicCollection()
    {
        using var store = new FaissVectorStore();

        var exception = Assert.Throws<ArgumentException>(() => store.GetCollection<int, Dictionary<string, object?>>("c", new() { Properties = [Key(), Vector()] }));
        Assert.Contains(nameof(VectorStore.GetDynamicCollection), exception.Message);

        Assert.Throws<ArgumentException>(() => new FaissCollection<object, Dictionary<string, object?>>(store, "c"));
    }

    /// <summary>Unknown names are passed on to the index factory of faiss.</summary>
    [Fact]
    public async Task FactoryStrings_CreateCustomIndexes()
    {
        var floats = Create(Key(), Vector(distance: "HNSW8,Flat"));
        var bytes = Create(Key(), Vector(type: typeof(byte[]), kind: "BHNSW8", distance: DistanceFunction.HammingDistance));

        await RunAsync(floats, id => new ReadOnlyMemory<float>([id, 0, 0, 0]));
        await RunAsync(bytes, id => new[] { (byte)((1 << id) - 1), (byte)0, (byte)0, (byte)0 });

        static async Task RunAsync(VectorStoreCollection<object, Dictionary<string, object?>> collection, Func<int, object> vector)
        {
            await collection.EnsureCollectionExistsAsync();
            await collection.UpsertAsync(Enumerable.Range(1, 5).Select(id => new Dictionary<string, object?> { ["Id"] = id, ["Vector"] = vector(id) }));
            await collection.DeleteAsync(1);

            var ids = await collection.SearchAsync(vector(0), top: 3).Select(hit => (int)hit.Record["Id"]!).ToListAsync();
            Assert.Equal([2, 3, 4], ids);
        }
    }

    /// <summary>The factory string already defines the index, so the kind would be ignored.</summary>
    [Theory]
    [InlineData(IndexKind.Flat)]
    [InlineData(IndexKind.Hnsw)]
    [InlineData(IndexKind.IvfFlat)]
    [InlineData("made up")]
    public void FactoryString_WithAnIndexKind_IsRejected(string kind)
    {
        var exception = Assert.Throws<NotSupportedException>(() => Create(Key(), Vector(kind: kind, distance: "HNSW8,Flat")));

        Assert.Contains(kind, exception.Message);
        Assert.Contains("HNSW8,Flat", exception.Message);
    }

    [Fact]
    public async Task InvalidFactoryString_ReportsTheFaissError()
    {
        var collection = Create(Key(), Vector(distance: "no such index"));

        var exception = await Assert.ThrowsAsync<VectorStoreException>(() => collection.EnsureCollectionExistsAsync());

        Assert.IsAssignableFrom<FaissException>(exception.InnerException);
        Assert.Equal(("faiss", "c", "EnsureCollectionExists"), (exception.VectorStoreSystemName, exception.CollectionName, exception.OperationName));
        Assert.False(await collection.CollectionExistsAsync());
    }

    [Fact]
    public async Task CustomFloatHnsw_WithManyDuplicates_StillFindsEverything()
    {
        var collection = Create(Key(), Vector(distance: "HNSW8,Flat"));
        await collection.EnsureCollectionExistsAsync();

        var records = Enumerable.Range(0, 600).Select(id => new Dictionary<string, object?>
        {
            ["Id"] = id,
            ["Vector"] = new ReadOnlyMemory<float>(id < 550 ? [1, 0, 0, 0] : [id, 0, 0, 0]),
        });
        await collection.UpsertAsync(records);

        var hits = await collection.SearchAsync(new ReadOnlyMemory<float>([580, 0, 0, 0]), top: 600).ToListAsync();

        Assert.Equal(600, hits.Count);
        Assert.Equal(600, hits.Select(hit => (int)hit.Record["Id"]!).Distinct().Count());
    }

    [Fact]
    public async Task CustomFloatHnswWithRefine_UnfilteredSearchWorks()
    {
        var collection = Create(Key(), Vector(distance: "HNSW8,RFlat"));
        await collection.EnsureCollectionExistsAsync();

        await collection.UpsertAsync(Enumerable.Range(0, 20).Select(id => new Dictionary<string, object?>
        {
            ["Id"] = id,
            ["Vector"] = new ReadOnlyMemory<float>([id, 0, 0, 0]),
        }));

        var hits = await collection.SearchAsync(new ReadOnlyMemory<float>([10, 0, 0, 0]), top: 3).ToListAsync();

        Assert.Equal(10, (int)hits[0].Record["Id"]!);
    }
}
