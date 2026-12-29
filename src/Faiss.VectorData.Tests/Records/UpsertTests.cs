using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Records;

public class UpsertTests
{
    [Fact]
    public async Task ReadmeScenario_Works()
    {
        using VectorStore store = new FaissVectorStore();
        var notes = store.GetCollection<string, Note>("notes");
        await notes.EnsureCollectionExistsAsync();

        await notes.UpsertAsync([
            new Note { Id = "a", Vector = [1, 0, 0] },
            new Note { Id = "b", Vector = [0, 1, 0] },
            new Note { Id = "mix", Vector = [0.5f, 0.5f, 0] },
        ]);

        Assert.Equal(["a", "mix"], await notes.SearchAsync(new float[] { 1, 0, 0 }, top: 2).Select(hit => hit.Record.Id).ToListAsync());
        Assert.Equal(["mix", "b"], await notes.SearchAsync(new float[] { 1, 0, 0 }, top: 2, new() { Skip = 1 }).Select(hit => hit.Record.Id).ToListAsync());

        await notes.DeleteAsync("b");
        Assert.Equal(["mix", "a"], await notes.SearchAsync(new float[] { 0, 1, 0 }, top: 3).Select(hit => hit.Record.Id).ToListAsync());
    }

    [Fact]
    public async Task Upsert_WithTheSameKeyTwiceInOneBatch_KeepsTheLastOne()
    {
        var collection = await Note.CreateCollectionAsync(
            new Note { Id = "a", Title = "first", Vector = [1, 0, 0] },
            new Note { Id = "b", Title = "other", Vector = [5, 0, 0] },
            new Note { Id = "a", Title = "last", Vector = [2, 0, 0] });

        var hits = await collection.SearchAsync(new float[] { 2, 0, 0 }, top: 10).ToListAsync();

        Assert.Equal([("last", 0), ("other", 9)], hits.Select(hit => (hit.Record.Title!, hit.Score!.Value)));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(7)]
    [InlineData(8)]
    public async Task Upsert_SplitIntoChunks_StoresEverythingAndKeepsTheLastDuplicate(int batchSize)
    {
        // 7 records, id 1 appears in the first and in the last chunk
        int[] ids = [1, 2, 3, 4, 5, 6, 1];
        using var collection = TestCollection.Create(IndexKind.Flat, DistanceFunction.EuclideanSquaredDistance, dimensions: 1, batchSize: batchSize);
        await collection.EnsureExistsAsync();

        await collection.UpsertAsync(ids.Select((id, position) => new Entry(id, Tag: position, new float[] { position })));

        Assert.Equal([(1, 6), (6, 5), (5, 4), (4, 3), (3, 2), (2, 1)], (await collection.SearchAsync(new float[] { 6 }, top: 10)).Select(hit => (hit.Id, hit.Tag)));
    }

    [Fact]
    public async Task Upsert_WithOneBadVector_ChangesNothing()
    {
        var collection = await Note.CreateCollectionAsync(new Note { Id = "a", Title = "old", Vector = [1, 0, 0] });

        await Assert.ThrowsAsync<ArgumentException>(() => collection.UpsertAsync([
            new Note { Id = "a", Title = "new", Vector = [2, 0, 0] },
            new Note { Id = "b", Vector = [1, 2] },
        ]));

        var hit = Assert.Single(await collection.SearchAsync(new float[] { 1, 0, 0 }, top: 10).ToListAsync());
        Assert.Equal(("a", "old", 0d), (hit.Record.Id, hit.Record.Title, hit.Score));
    }

    [Fact]
    public async Task StoredRecord_IsIndependentOfTheCallersObjects()
    {
        var note = new Note { Id = "a", Title = "stored", Tags = ["stored"], Links = ["stored"], Vector = [1, 2, 3] };
        var collection = await Note.CreateCollectionAsync(note);

        note.Title = "changed";
        note.Tags[0] = "changed";
        note.Links[0] = "changed";
        note.Vector[0] = 99;
        await AssertUnchangedAsync();

        var returned = (await collection.GetAsync("a", new() { IncludeVectors = true }))!;
        returned.Title = "changed";
        returned.Tags![0] = "changed";
        returned.Links!.Clear();
        returned.Vector[0] = 99;
        await AssertUnchangedAsync();

        async Task AssertUnchangedAsync()
        {
            var stored = (await collection.GetAsync("a", new() { IncludeVectors = true }))!;
            Assert.Equal("stored", stored.Title);
            Assert.Equal(["stored"], stored.Tags!);
            Assert.Equal(["stored"], stored.Links!);
            Assert.Equal([1, 2, 3], stored.Vector);
        }
    }

    /// <summary>Cosine and binary IVF collections hand out vectors from memory instead of from the index.</summary>
    [Theory]
    [InlineData(IndexKind.Flat, DistanceFunction.CosineSimilarity)]
    [InlineData(IndexKind.IvfFlat, DistanceFunction.CosineSimilarity)]
    [InlineData(IndexKind.IvfFlat, DistanceFunction.HammingDistance)]
    public async Task ReturnedVector_IsACopy(string kind, string distance)
    {
        Array original = distance == DistanceFunction.HammingDistance ? new byte[] { 3, 4 } : new float[] { 3, 4 };
        using var collection = await TestCollection.CreateWithAsync(kind, distance, [new Entry(1, 0, original)], dimensions: 2);

        Array returned = (await collection.GetAsync(1))!.Vector;
        if (returned is byte[] bytes)
            bytes[0] = 99;
        else
            ((float[])returned)[0] = 99;

        Assert.Equal(original, (await collection.GetAsync(1))!.Vector);
    }

    [Fact]
    public async Task Records_MayComeFromTheCollectionItself()
    {
        var collection = await Note.CreateCollectionAsync(new Note { Id = "a", Rank = 1 }, new Note { Id = "b", Rank = 2 });

        IEnumerable<Note> Raised() => collection.GetAsync(note => true, top: 10, new() { IncludeVectors = true }).ToBlockingEnumerable().Select(note =>
        {
            note.Rank += 10;
            return note;
        });
        await Task.Run(() => collection.UpsertAsync(Raised())).WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Equal([11, 12], await collection.GetAsync(note => true, top: 10).Select(note => note.Rank).Order().ToListAsync());

        await Task.Run(() => collection.DeleteAsync(Raised().Select(note => note.Id))).WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Empty(await collection.GetAsync(note => true, top: 10).ToListAsync());
    }

    [Fact]
    public async Task Upsert_OfNothing_DoesNothing()
    {
        var collection = await Note.CreateCollectionAsync();

        await collection.UpsertAsync([]);
        await collection.DeleteAsync([]);

        Assert.Empty(await collection.GetAsync(note => true, top: 10).ToListAsync());
    }

    [Fact]
    public async Task DefaultKeys_AreOrdinaryKeys_UnlessTheyAreGenerated()
    {
        using var numbers = await TestCollection.CreateWithAsync(IndexKind.Flat, DistanceFunction.EuclideanDistance, [new Entry(0, 5, new float[8])]);
        Assert.Equal(5, (await numbers.GetAsync(0))!.Tag);

        var collection = await Note.CreateCollectionAsync(new Note { Id = "", Rank = 7 });
        Assert.Equal(7, (await collection.GetAsync(""))!.Rank);

        await Assert.ThrowsAsync<ArgumentException>(() => collection.UpsertAsync(new Note { Id = null! }));
    }

    [Fact]
    public async Task Delete_IgnoresUnknownAndRepeatedKeys()
    {
        var collection = await Note.CreateCollectionAsync(new Note { Id = "a" }, new Note { Id = "b" });

        await collection.DeleteAsync(["a", "missing", "a"]);
        await collection.DeleteAsync("a");

        Assert.Equal("b", Assert.Single(await collection.GetAsync(note => true, top: 10).ToListAsync()).Id);
    }

    [Fact]
    public async Task Delete_WithNullKeyInBatch_LeavesTheCollectionIntact()
    {
        var collection = await Note.CreateCollectionAsync(
            new Note { Id = "a", Vector = [1, 0, 0] },
            new Note { Id = "b", Vector = [0, 1, 0] });

        await Assert.ThrowsAsync<ArgumentNullException>(() => collection.DeleteAsync((string)null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => collection.DeleteAsync(["a", null!]));

        // A partial delete that skipped RemoveFromIndex would make searches crash with KeyNotFoundException
        Assert.NotNull(await collection.GetAsync("a"));
        Assert.Equal(["a", "b"], await collection.SearchAsync(new float[] { 1, 0, 0 }, top: 10).Select(hit => hit.Record.Id).ToListAsync());
    }

    [Fact]
    public async Task Upsert_WithNullRecord_ThrowsArgumentNullExceptionWithoutChangingAnything()
    {
        var collection = await Note.CreateCollectionAsync(new Note { Id = "a", Title = "old" });

        await Assert.ThrowsAsync<ArgumentNullException>(() => collection.UpsertAsync((Note)null!));
        await Assert.ThrowsAsync<ArgumentNullException>(() => collection.UpsertAsync([new Note { Id = "a", Title = "new" }, null!]));

        Assert.Equal("old", (await collection.GetAsync("a"))!.Title);
    }
}
