using Faiss.Exceptions;
using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Contracts;

public class ErrorTests
{
    private static readonly Dictionary<string, Func<VectorStoreCollection<string, Note>, Task>> Operations = new()
    {
        ["get"] = notes => notes.GetAsync("a"),
        ["get many"] = notes => notes.GetAsync(["a"]).ToListAsync().AsTask(),
        ["get none"] = notes => notes.GetAsync([]).ToListAsync().AsTask(),
        ["get by filter"] = notes => notes.GetAsync(note => true, top: 1).ToListAsync().AsTask(),
        ["search"] = notes => notes.SearchAsync(new float[3], top: 1).ToListAsync().AsTask(),
        ["upsert"] = notes => notes.UpsertAsync(new Note { Id = "a" }),
        ["upsert none"] = notes => notes.UpsertAsync([]),
        ["delete"] = notes => notes.DeleteAsync("a"),
        ["delete none"] = notes => notes.DeleteAsync([]),
    };

    public static TheoryData<string> OperationNames => new(Operations.Keys);

    [Theory]
    [MemberData(nameof(OperationNames))]
    public async Task MissingCollection_IsReported(string operation)
    {
        using var store = new FaissVectorStore();
        var collection = store.GetCollection<string, Note>("missing");
        await AssertMissingAsync();

        await collection.EnsureCollectionExistsAsync();
        await Operations[operation](collection);

        await collection.EnsureCollectionDeletedAsync();
        await AssertMissingAsync();

        async Task AssertMissingAsync()
        {
            var exception = await Assert.ThrowsAsync<VectorStoreException>(() => Operations[operation](collection));
            Assert.Contains("'missing' does not exist", exception.Message);
        }
    }

    [Fact]
    public async Task InvalidArguments_AreRejected()
    {
        var notes = await Note.CreateCollectionAsync(new Note { Id = "a" });

        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => notes.SearchAsync(new float[3], top: 0).ToListAsync().AsTask());
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => notes.GetAsync(note => true, top: 0).ToListAsync().AsTask());
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.SearchAsync<float[]>(null!, top: 1).ToListAsync().AsTask());
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.GetAsync(filter: null!, top: 1).ToListAsync().AsTask());
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.UpsertAsync((Note)null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.UpsertAsync((IEnumerable<Note>)null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.UpsertAsync([null!]));
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.DeleteAsync((string)null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.DeleteAsync((IEnumerable<string>)null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.DeleteAsync(["a", null!]));
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.GetAsync((string)null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.GetAsync((IEnumerable<string>)null!).ToListAsync().AsTask());
        await Assert.ThrowsAsync<ArgumentNullException>(() => notes.GetAsync(["a", null!]).ToListAsync().AsTask());

        Assert.Throws<ArgumentOutOfRangeException>(() => new FaissCollectionOptions { BatchSize = 0 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new FaissCollectionOptions { BatchSize = -1 });

        foreach (int length in new[] { 0, 2, 4 })
        {
            Assert.Contains("3 dimensions", (await Assert.ThrowsAsync<ArgumentException>(() => notes.SearchAsync(new float[length], top: 1).ToListAsync().AsTask())).Message);
            Assert.Contains("3 dimensions", (await Assert.ThrowsAsync<ArgumentException>(() => notes.UpsertAsync(new Note { Id = "b", Vector = new float[length] }))).Message);
        }

        await Assert.ThrowsAsync<ArgumentException>(() => notes.UpsertAsync(new Note { Id = "b", Vector = null! }));

        foreach (float component in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            await Assert.ThrowsAsync<ArgumentException>(() => notes.UpsertAsync(new Note { Id = "b", Vector = [0, component, 0] }));
            await Assert.ThrowsAsync<ArgumentException>(() => notes.SearchAsync(new[] { 0, component, 0 }, top: 1).ToListAsync().AsTask());
        }

        Assert.Null(await notes.GetAsync("b"));
    }

    /// <summary>Custom indexes make it possible to provoke errors inside of faiss: each of these lacks one capability.</summary>
    [Fact]
    public async Task FaissErrors_AreWrappedWithTheirContext()
    {
        // An IVF index from a factory string is never trained
        var untrained = Create<float[]>(null, "IVF4,Flat");
        await untrained.EnsureCollectionExistsAsync();
        await AssertWrappedAsync("Upsert", () => untrained.UpsertAsync(new Item<float[]> { Id = 1, Vector = new float[8] }));
        Assert.Null(await untrained.GetAsync(1));

        // LSH cannot exclude the deleted record
        var unfilterable = Create<float[]>(null, "LSH");
        await unfilterable.EnsureCollectionExistsAsync();
        await unfilterable.UpsertAsync([new Item<float[]> { Id = 1, Vector = new float[8] }, new Item<float[]> { Id = 2, Vector = new float[8] }]);
        await unfilterable.DeleteAsync(1);
        await AssertWrappedAsync("Search", () => unfilterable.SearchAsync(new float[8], top: 1).ToListAsync().AsTask());

        // A hash index cannot give back its vectors
        var unreadable = Create<byte[]>("BHash8", DistanceFunction.HammingDistance);
        await unreadable.EnsureCollectionExistsAsync();
        await unreadable.UpsertAsync(new Item<byte[]> { Id = 1, Vector = new byte[8] });
        await AssertWrappedAsync("Get", () => unreadable.GetAsync(1, new() { IncludeVectors = true }));
        await AssertWrappedAsync("Get", () => unreadable.GetAsync(item => true, top: 1, new() { IncludeVectors = true }).ToListAsync().AsTask());
        Assert.NotNull(await unreadable.GetAsync(1));

        static VectorStoreCollection<int, Item<TVector>> Create<TVector>(string? kind, string distance)
            => new FaissVectorStore().GetCollection<int, Item<TVector>>("c", Definitions.Item<TVector>(kind, distance));

        static async Task AssertWrappedAsync(string operation, Func<Task> action)
        {
            var exception = await Assert.ThrowsAsync<VectorStoreException>(action);
            Assert.IsAssignableFrom<FaissException>(exception.InnerException);
            Assert.Equal(("faiss", "c", operation), (exception.VectorStoreSystemName, exception.CollectionName, exception.OperationName));
        }
    }

    [Fact]
    public async Task VectorsWithNaNOrInfinity_AreRejectedAtEveryPosition()
    {
        foreach (int dimensions in new[] { 1, 7, 8, 16, 37 })
        {
            using var collection = TestCollection.Create(IndexKind.Flat, DistanceFunction.EuclideanDistance, dimensions);
            await collection.EnsureExistsAsync();

            float[] vector = new float[dimensions];
            for (int position = 0; position < dimensions; position++)
            {
                foreach (float component in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
                {
                    vector[position] = component;
                    await Assert.ThrowsAsync<ArgumentException>(() => collection.UpsertAsync([new Entry(1, 0, vector)]));
                }

                // The largest numbers are fine, even though adding them up would not be
                vector[position] = position % 2 == 0 ? float.MaxValue : float.MinValue;
                await collection.UpsertAsync([new Entry(1, 0, vector)]);
            }
        }
    }

    [Fact]
    public async Task InvalidVectorInABatch_IsReportedWithItsKey()
    {
        var notes = await Note.CreateCollectionAsync();

        foreach (float[]? vector in new[] { null, new float[2], [0, float.NaN, 0] })
        {
            // The duplicate is dropped before, so positions in the batch do not match those of the given records
            Note[] batch = [new() { Id = "a" }, new() { Id = "a" }, new() { Id = "broken", Vector = vector! }, new() { Id = "c" }];

            var exception = await Assert.ThrowsAsync<ArgumentException>(() => notes.UpsertAsync(batch));

            Assert.Contains("'broken'", exception.Message);
        }

        var searchException = await Assert.ThrowsAsync<ArgumentException>(() => notes.SearchAsync(new float[2], top: 1).ToListAsync().AsTask());
        Assert.DoesNotContain("key", searchException.Message);
    }

    [Fact]
    public async Task InvalidCollectionNames_AreRejected()
    {
        using var store = new FaissVectorStore();

        Assert.Throws<ArgumentNullException>(() => store.GetCollection<string, Note>(null!));
        Assert.Throws<ArgumentException>(() => store.GetCollection<string, Note>(" "));
        Assert.Throws<ArgumentNullException>(() => store.GetDynamicCollection("c", null!));
        Assert.Throws<ArgumentNullException>(() => new FaissCollection<string, Note>(null!, "c"));
        Assert.Equal("name", (await Assert.ThrowsAsync<ArgumentNullException>(() => store.CollectionExistsAsync(null!))).ParamName);
        Assert.Equal("name", (await Assert.ThrowsAsync<ArgumentNullException>(() => store.EnsureCollectionDeletedAsync(null!))).ParamName);
    }

    [Fact]
    public async Task Search_ByAnUnknownVectorProperty_IsRejected()
    {
        var notes = await Note.CreateCollectionAsync(new Note { Id = "a" });

        Assert.Single(await notes.SearchAsync(new float[3], top: 1, new() { VectorProperty = note => note.Vector }).ToListAsync());
        await Assert.ThrowsAsync<InvalidOperationException>(() => notes.SearchAsync(new float[3], top: 1, new() { VectorProperty = note => note.Title }).ToListAsync().AsTask());
    }
}
