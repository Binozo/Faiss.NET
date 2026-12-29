using System.Linq.Expressions;
using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Search;

/// <summary>Filters beyond what the conformance suite covers.</summary>
public class FilterTests
{
    private static readonly Note[] Notes =
    [
        new() { Id = "a", Title = "Alpha", Rank = 1, Tags = ["x", "y"], Links = ["1"], Vector = [1, 0, 0] },
        new() { Id = "b", Title = "Beta", Rank = 2, Tags = ["y", "x"], Links = ["1", "2"], Vector = [2, 0, 0] },
        new() { Id = "c", Title = null, Rank = 3, Tags = null, Links = null, Vector = [3, 0, 0] },
    ];

    private static readonly string[]? NoTags = null;

    public static TheoryData<string, Expression<Func<Note, bool>>, string> Filters => new()
    {
        { "array equal to a null variable", note => note.Tags == NoTags, "c" },
        { "key", note => note.Id == "b", "b" },
        { "method call", note => note.Title != null && note.Title.StartsWith("A"), "a" },
        { "arithmetic", note => note.Rank * 2 > 3, "bc" },
        { "array equal", note => note.Tags == new[] { "x", "y" }, "a" },
        { "array not equal", note => note.Tags != new[] { "x", "y" }, "bc" },
        { "array is null", note => note.Tags == null, "c" },
        { "array is not null", note => note.Tags != null, "ab" },
        { "list equal", note => note.Links == new List<string> { "1", "2" }, "b" },
        { "nested array equal", note => note.Rank < 9 && !(note.Tags == new[] { "x", "y" }), "bc" },
        { "everything", note => true, "abc" },
        { "nothing", note => false, "" },
    };

    [Theory]
    [MemberData(nameof(Filters), DisableDiscoveryEnumeration = true)]
    public async Task Filter_SelectsTheSameRecordsForSearchAndGet(string name, Expression<Func<Note, bool>> filter, string expected)
    {
        var collection = await Note.CreateCollectionAsync(Notes);

        var found = await collection.SearchAsync(new float[3], top: 10, new() { Filter = filter }).Select(result => result.Record.Id).ToListAsync();
        var got = await collection.GetAsync(filter, top: 10).Select(note => note.Id).ToListAsync();

        Assert.True(expected == string.Concat(found), $"Search with filter '{name}' returned '{string.Concat(found)}'.");
        Assert.True(expected == string.Concat(got.Order()), $"Get with filter '{name}' returned '{string.Concat(got)}'.");
    }

    /// <summary>The store keeps the records it has built for filters. Nobody may be able to change those, and they must not become outdated.</summary>
    [Fact]
    public async Task RepeatedFilters_SeeTheStoredValuesAndNotWhatCallersDidWithTheirResults()
    {
        var collection = await Note.CreateCollectionAsync(Notes);

        var found = (await collection.SearchAsync(new float[3], top: 1, new() { Filter = note => note.Id == "b" }).ToListAsync()).Single().Record;
        var got = (await collection.GetAsync(note => note.Id == "b", top: 1).ToListAsync()).Single();
        foreach (var note in new[] { found, got })
        {
            note.Rank = 100;
            note.Tags![0] = "changed";
            note.Links!.Clear();
        }

        Assert.Equal(["b"], await FindAsync(note => note.Rank == 2 && note.Tags == new[] { "y", "x" } && note.Links == new List<string> { "1", "2" }));

        await collection.UpsertAsync(new Note { Id = "b", Title = "New", Rank = 50, Vector = [2, 0, 0] });
        Assert.Empty(await FindAsync(note => note.Rank == 2));
        Assert.Equal(["b"], await FindAsync(note => note.Rank == 50 && note.Tags == null));

        await collection.DeleteAsync("b");
        Assert.Empty(await FindAsync(note => note.Rank == 50));

        async Task<List<string>> FindAsync(Expression<Func<Note, bool>> filter)
        {
            var ids = await collection.SearchAsync(new float[3], top: 10, new() { Filter = filter }).Select(result => result.Record.Id).ToListAsync();
            Assert.Equal(ids, await collection.GetAsync(filter, top: 10).Select(note => note.Id).ToListAsync());
            return ids;
        }
    }

    [Fact]
    public async Task Filter_CannotSeeTheVector()
    {
        // Filters run before the search, on records without their vector
        var collection = await Note.CreateCollectionAsync(Notes);

        Assert.Empty(await collection.GetAsync(note => note.Vector.Length > 0 && note.Vector[0] > 0, top: 10).ToListAsync());
    }

    [Fact]
    public async Task Filter_ThatThrows_ReportsTheOriginalErrorAndReleasesTheLock()
    {
        var collection = await Note.CreateCollectionAsync(Notes);

        // Title is null for one of the records
        await Assert.ThrowsAsync<NullReferenceException>(() => collection.SearchAsync(new float[3], top: 1, new() { Filter = note => note.Title!.Length > 0 }).ToListAsync().AsTask());
        await Assert.ThrowsAsync<NullReferenceException>(() => collection.GetAsync(note => note.Title!.Length > 0, top: 1).ToListAsync().AsTask());

        // A lock that was not released would block this forever
        await Task.Run(() => collection.DeleteAsync("a")).WaitAsync(TimeSpan.FromSeconds(30));
    }

    [Fact]
    public async Task Filter_ThatReentrantlyWrites_DoesNotDeadlockTheCollection()
    {
        var collection = await Note.CreateCollectionAsync(Notes);

        Func<string, bool> deleteAndMatch = id =>
        {
            collection.DeleteAsync(id).GetAwaiter().GetResult();
            return true;
        };

        await Assert.ThrowsAsync<LockRecursionException>(() => collection.SearchAsync(new float[3], top: 1, new()
        {
            Filter = note => deleteAndMatch(note.Id),
        }).ToListAsync().AsTask());

        // A leaked writer lock would deadlock this forever
        await Task.Run(() => collection.DeleteAsync("a")).WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Null(await collection.GetAsync("a"));
    }
}
