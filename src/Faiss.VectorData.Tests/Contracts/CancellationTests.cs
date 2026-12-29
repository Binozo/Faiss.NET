using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Contracts;

public class CancellationTests
{
    private static readonly CancellationToken Cancelled = new(canceled: true);

    private static readonly Dictionary<string, Func<FaissVectorStore, VectorStoreCollection<string, Note>, Task>> Operations = new()
    {
        ["store: exists"] = (store, _) => store.CollectionExistsAsync("notes", Cancelled),
        ["store: list"] = (store, _) => store.ListCollectionNamesAsync(Cancelled).ToListAsync().AsTask(),
        ["store: delete"] = (store, _) => store.EnsureCollectionDeletedAsync("notes", Cancelled),
        ["exists"] = (_, notes) => notes.CollectionExistsAsync(Cancelled),
        ["create"] = (store, _) => store.GetCollection<string, Note>("new").EnsureCollectionExistsAsync(Cancelled),
        ["drop"] = (_, notes) => notes.EnsureCollectionDeletedAsync(Cancelled),
        ["get"] = (_, notes) => notes.GetAsync("a", cancellationToken: Cancelled),
        ["get many"] = (_, notes) => notes.GetAsync(["a"], cancellationToken: Cancelled).ToListAsync().AsTask(),
        ["get by filter"] = (_, notes) => notes.GetAsync(note => true, top: 1, cancellationToken: Cancelled).ToListAsync().AsTask(),
        ["search"] = (_, notes) => notes.SearchAsync(new float[3], top: 1, cancellationToken: Cancelled).ToListAsync().AsTask(),
        ["upsert"] = (_, notes) => notes.UpsertAsync(new Note { Id = "b" }, Cancelled),
        ["upsert many"] = (_, notes) => notes.UpsertAsync([new Note { Id = "b" }], Cancelled),
        ["upsert none"] = (_, notes) => notes.UpsertAsync([], Cancelled),
        ["delete"] = (_, notes) => notes.DeleteAsync("a", Cancelled),
        ["delete many"] = (_, notes) => notes.DeleteAsync(["a"], Cancelled),
    };

    public static TheoryData<string> OperationNames => new(Operations.Keys);

    [Theory]
    [MemberData(nameof(OperationNames))]
    public async Task CancelledToken_StopsTheOperationBeforeItDoesAnything(string operation)
    {
        using var store = new FaissVectorStore();
        var notes = store.GetCollection<string, Note>("notes");
        await notes.EnsureCollectionExistsAsync();
        await notes.UpsertAsync(new Note { Id = "a" });

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Operations[operation](store, notes));

        Assert.Equal(["notes"], await store.ListCollectionNamesAsync().ToListAsync());
        Assert.Equal(["a"], await notes.GetAsync(note => true, top: 10).Select(note => note.Id).ToListAsync());
    }

    [Fact]
    public async Task CancellingBetweenChunks_StopsTheUpsert()
    {
        using var cancellation = new CancellationTokenSource();
        var collection = new FaissCollection<string, Note>(new FaissVectorStore(), "notes", new FaissCollectionOptions { BatchSize = 1 });
        await collection.EnsureCollectionExistsAsync();

        IEnumerable<Note> Records()
        {
            yield return new Note { Id = "a" };
            cancellation.Cancel();
            yield return new Note { Id = "b" };
        }

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => collection.UpsertAsync(Records(), cancellation.Token));

        Assert.Null(await collection.GetAsync("b"));
    }
}
