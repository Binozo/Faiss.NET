using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Search;

public class BinaryVectorTests
{
    [Theory]
    [InlineData(IndexKind.Flat)]
    [InlineData(IndexKind.Hnsw)]
    [InlineData(IndexKind.IvfFlat)]
    public async Task Score_IsTheNumberOfDifferentBits(string kind)
    {
        Entry[] entries =
        [
            new(1, 0, new byte[] { 0b0000_0000, 0b0000_0000 }),
            new(2, 0, new byte[] { 0b0000_0001, 0b0000_0000 }),
            new(3, 0, new byte[] { 0b1111_1111, 0b0000_0011 }),
            new(4, 0, new byte[] { 0b1111_1111, 0b1111_1111 }),
        ];
        using var collection = await TestCollection.CreateWithAsync(kind, DistanceFunction.HammingDistance, entries, dimensions: 2);

        var hits = await collection.SearchAsync(new byte[2], top: 4);

        Assert.Equal([(1, 0), (2, 1), (3, 10), (4, 16)], hits.Select(hit => (hit.Id, hit.Score)));
    }

    [Fact]
    public async Task ByteVectors_UseHammingDistanceByDefault()
    {
        using var store = new FaissVectorStore();
        var collection = store.GetCollection<int, Item<byte[]>>("c", Definitions.Item<byte[]>(dimensions: 1));
        await collection.EnsureCollectionExistsAsync();
        await collection.UpsertAsync(new Item<byte[]> { Id = 1, Vector = [0b0000_0111] });

        Assert.Equal(3, (await collection.SearchAsync(new byte[1], top: 1).SingleAsync()).Score);

        await store.GetCollection<int, Item<byte[]>>("c", Definitions.Item<byte[]>(IndexKind.Flat, DistanceFunction.HammingDistance, dimensions: 1)).EnsureCollectionExistsAsync();
    }

    [Fact]
    public async Task Search_WithTheWrongKindOfVector_IsRejected()
    {
        using var store = new FaissVectorStore();
        var binary = store.GetCollection<int, Item<byte[]>>("binary", Definitions.Item<byte[]>());
        var floats = store.GetCollection<int, Item<float[]>>("floats", Definitions.Item<float[]>());
        await binary.EnsureCollectionExistsAsync();
        await floats.EnsureCollectionExistsAsync();

        await Assert.ThrowsAsync<NotSupportedException>(() => binary.SearchAsync(new float[8], top: 1).ToListAsync().AsTask());
        await Assert.ThrowsAsync<NotSupportedException>(() => floats.SearchAsync(new byte[8], top: 1).ToListAsync().AsTask());
    }
}
