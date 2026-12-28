using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Concurrency;
public class ConcurrencyTests
{
    private const int Workers = 16;
    private const int Records = 500;
    private static readonly int Iterations = 200 * Stress.Factor;

    private static Entry[] CreateEntries(string distance, int count = Records)
    {
        var random = new Random(1);
        return Enumerable.Range(0, count).Select(id => new Entry(id, Tag: id % 5, TestVectors.Grid(random, distance, TestCollection.DefaultDimensions))).ToArray();
    }

    /// <summary>faiss modifies the search parameters during a search. Sharing them between searches crashed as soon as one record was deleted.</summary>
    [Fact]
    public Task Searches_InParallel_ReturnTheSameAsOneByOne() => Isolated.RunAsync(this, async () =>
    {
        foreach (var (kind, distance) in IndexCases.All.Select(row => row.Data))
        {
            var entries = CreateEntries(distance, count: 1200);
            using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);
            await collection.DeleteAsync(0, 1, 2);

            var expected = new List<Hit>[20];
            for (int i = 0; i < expected.Length; i++)
                expected[i] = await collection.SearchAsync(entries[i].Vector, top: 10, tag: i % 2 == 0 ? 3 : null);

            await Stress.InParallelAsync(Workers, async worker =>
            {
                for (int n = 0; n < Iterations; n++)
                {
                    int i = (worker + n) % expected.Length;
                    Assert.Equal(expected[i], await collection.SearchAsync(entries[i].Vector, top: 10, tag: i % 2 == 0 ? 3 : null));
                }
            });
        }
    });

    [Fact]
    public Task ReadersAndWriters_NeverSeeHalfWrittenRecords() => Isolated.RunAsync(this, async () =>
    {
        foreach (var (kind, distance) in IndexCases.All.Select(row => row.Data))
        {
            Entry Version(int id, int version) => new(id, version, TestVectors.Grid(new Random(id * 1000 + version), distance, TestCollection.DefaultDimensions));

            using var collection = await TestCollection.CreateWithAsync(kind, distance, Enumerable.Range(0, Records).Select(id => Version(id, 0)));
            Array query = Version(0, 0).Vector;

            await Stress.InParallelAsync(Workers, async worker =>
            {
                var random = new Random(worker);
                for (int i = 0; i < Iterations; i++)
                {
                    int id = random.Next(Records);
                    switch (worker % 4)
                    {
                        case 0:
                            await collection.UpsertAsync([Version(id, random.Next(100)), Version(random.Next(2 * Records), random.Next(100))]);
                            break;
                        case 1 when i % 5 == 0:
                            await collection.DeleteAsync(id);
                            break;
                        case 1:
                            if (await collection.GetAsync(id) is { } entry)
                                Assert.Equal(Version(id, entry.Tag).Vector, entry.Vector);
                            break;
                        default:
                            var hits = await collection.SearchAsync(query, top: 10, tag: worker % 4 == 3 ? random.Next(100) : null);
                            collection.AssertCorrect(hits.Select(hit => Version(hit.Id, hit.Tag)).ToArray(), hits, exact: false, query, top: 10);
                            break;
                    }
                }
            });

            var remaining = new List<Entry>();
            foreach (int id in await collection.GetIdsAsync())
                remaining.Add((await collection.GetAsync(id))!);
            collection.AssertCorrect(remaining, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
        }
    });

    [Fact]
    public Task Upserts_InParallel_AreAllStored() => Isolated.RunAsync(this, async () =>
    {
        foreach (var (kind, distance) in IndexCases.All.Select(row => row.Data))
        {
            var entries = CreateEntries(distance, count: 1600);
            using var collection = await TestCollection.CreateWithAsync(kind, distance, []);

            await Stress.InParallelAsync(Workers, async worker =>
            {
                foreach (var batch in entries.Where(entry => entry.Id % Workers == worker).Chunk(10))
                    await collection.UpsertAsync(batch);
            });

            Array query = entries[0].Vector;
            collection.AssertCorrect(entries, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
        }
    });

    [Fact]
    public Task Searches_MakeProgress_WhileManyWritersAreBusy() => Isolated.RunAsync(this, async () =>
    {
        var entries = CreateEntries(DistanceFunction.EuclideanDistance);
        using var collection = await TestCollection.CreateWithAsync(IndexKind.Flat, DistanceFunction.EuclideanDistance, entries);

        using var searchesDone = new CancellationTokenSource();
        Task writers = Stress.InParallelAsync(4, async worker =>
        {
            while (!searchesDone.IsCancellationRequested)
                await collection.UpsertAsync([entries[worker]]);
        });

        try
        {
            await Stress.InParallelAsync(4, async worker =>
            {
                for (int i = 0; i < 200; i++)
                    await collection.SearchAsync(entries[worker].Vector, top: 5);
            }).WaitAsync(TimeSpan.FromSeconds(30));
        }
        finally
        {
            await searchesDone.CancelAsync();
        }

        await writers;
    });

    [Fact]
    public Task DeletingACollection_WhileItIsUsed_IsReportedAsMissing() => Isolated.RunAsync(this, async () =>
    {
        foreach (string kind in IndexCases.Kinds)
        {
            for (int round = 0; round < 10 * Stress.Factor; round++)
            {
                using var store = new FaissVectorStore();
                var entries = CreateEntries(DistanceFunction.CosineSimilarity);
                using var collection = TestCollection.Create(kind, DistanceFunction.CosineSimilarity, store: store);
                await collection.EnsureExistsAsync();
                await collection.UpsertAsync(entries);

                using var running = new CountdownEvent(Workers);
                Task users = Stress.InParallelAsync(Workers, async worker =>
                {
                    bool signaled = false;
                    try
                    {
                        while (true)
                        {
                            if (worker % 4 == 0)
                                await collection.UpsertAsync([entries[worker]]);
                            else
                                await collection.SearchAsync(entries[worker].Vector, top: 5);

                            if (!signaled)
                                signaled = running.Signal() || true;
                        }
                    }
                    catch (VectorStoreException exception)
                    {
                        Assert.Contains("does not exist", exception.Message);
                    }
                    finally
                    {
                        if (!signaled)
                            running.Signal();
                    }
                });

                Assert.True(running.Wait(TimeSpan.FromMinutes(1)));

                if (round % 2 == 0)
                    await store.EnsureCollectionDeletedAsync("items");
                else
                    store.Dispose();

                await users.WaitAsync(TimeSpan.FromMinutes(1));
            }
        }
    });

    [Fact]
    public async Task CreatingACollection_InParallel_CreatesItOnce()
    {
        for (int round = 0; round < 50 * Stress.Factor; round++)
        {
            using var store = new FaissVectorStore();
            var stored = new ConcurrentBag<int>();

            await Stress.InParallelAsync(Workers, async worker =>
            {
                using var collection = TestCollection.Create(IndexKind.Flat, DistanceFunction.EuclideanDistance, store: store);
                await collection.EnsureExistsAsync();
                await collection.UpsertAsync([new Entry(worker, 0, new float[8])]);
                stored.Add(worker);
            });

            using var reopened = TestCollection.Create(IndexKind.Flat, DistanceFunction.EuclideanDistance, store: store);
            Assert.Equal(stored.Order(), (await reopened.GetIdsAsync()).Order());
        }
    }

    [Fact]
    public Task DeletedCollectionsAndReplacedRecords_ReleaseTheirMemory() => Isolated.RunAsync(this, async () =>
    {
        const int megabytes = 4;
        using var store = new FaissVectorStore();

        foreach (var (kind, distance) in IndexCases.All.Select(row => row.Data))
        {
            int rounds = kind == IndexKind.IvfFlat && distance == DistanceFunction.HammingDistance ? 20 : 40;
            int count = kind == IndexKind.IvfFlat ? 1024 : 256;
            int bytesPerDimension = distance == DistanceFunction.HammingDistance ? 1 : kind == IndexKind.QuantizedFlat ? 2 : 4;
            int dimensions = megabytes * 1024 * 1024 / count / bytesPerDimension;
            var entries = TestVectors.Clustered(seed: 1, distance, count, dimensions).Select((vector, id) => new Entry(id, 0, vector)).ToArray();
            using var collection = TestCollection.Create(kind, distance, dimensions, store);
            await AssertDoesNotGrowAsync("deleting collections", async () =>
            {
                await collection.EnsureExistsAsync();
                await collection.UpsertAsync(entries);
                await collection.Training;
                await collection.EnsureDeletedAsync();
            });

            if (kind == IndexKind.IvfFlat)
            {
                // Deletes the collection at the moment when both the previous and the new index exist
                using var deletedStore = new FaissVectorStore();
                using var deleted = TestCollection.Create(kind, distance, dimensions, deletedStore, onIndexTrained: () => deletedStore.EnsureCollectionDeletedAsync("items").GetAwaiter().GetResult());
                await AssertDoesNotGrowAsync("deleting collections during the training", async () =>
                {
                    await deleted.EnsureExistsAsync();
                    await deleted.UpsertAsync(entries);
                    Task training = deleted.Training;
                    await training;
                    while (await deletedStore.CollectionExistsAsync("items"))
                    {
                        training = deleted.Training;
                        await training;
                    }
                });
            }

            if (kind != IndexKind.Hnsw)
            {
                await collection.EnsureExistsAsync();
                await AssertDoesNotGrowAsync("replacing records", async () =>
                {
                    await collection.UpsertAsync(entries);
                    await collection.Training;
                });
                await collection.EnsureDeletedAsync();
            }

            async Task AssertDoesNotGrowAsync(string what, Func<Task> round)
            {
                await round();
                GC.Collect();
                GC.WaitForPendingFinalizers();
                long before = MemoryInUse();

                // Finalizers would hide an index that nobody disposed, by releasing it at some later point
                using (FinalizerBlocker.Block())
                {
                    for (int i = 0; i < rounds; i++)
                        await round();

                    long grown = (MemoryInUse() - before) / (1024 * 1024);
                    Assert.True(grown < rounds * megabytes / 2, $"{kind} with {distance}: the process grew by {grown} MB while {what} {rounds} times, {megabytes} MB each.");
                }
            }
        }

        static long MemoryInUse()
        {
            // A normal collection keeps free heap memory for later. How much depends on the CPU cache, and it can look like a leak.
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
            using var process = Process.GetCurrentProcess();
            return process.WorkingSet64;
        }
    });

    /// <summary>Keeps the only finalizer thread of the process busy.</summary>
    private sealed class FinalizerBlocker
    {
        private static readonly ManualResetEventSlim Blocked = new();
        private static readonly ManualResetEventSlim Released = new();

        ~FinalizerBlocker()
        {
            Blocked.Set();
            Released.Wait();
        }

        public static IDisposable Block()
        {
            Blocked.Reset();
            Released.Reset();
            CreateGarbage();
            GC.Collect();
            Assert.True(Blocked.Wait(TimeSpan.FromSeconds(30)));
            return new Release();
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void CreateGarbage() => _ = new FinalizerBlocker();

        private sealed class Release : IDisposable
        {
            public void Dispose() => Released.Set();
        }
    }

    [Fact]
    public async Task DisposedStore_IsEmptyAndCanBeDisposedAgain()
    {
        var store = new FaissVectorStore();
        var collection = store.GetCollection<string, Note>("notes");
        await collection.EnsureCollectionExistsAsync();

        store.Dispose();
        store.Dispose();

        Assert.Empty(await store.ListCollectionNamesAsync().ToListAsync());
        await Assert.ThrowsAsync<VectorStoreException>(() => collection.GetAsync("a"));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => collection.EnsureCollectionExistsAsync());
        Assert.Empty(await store.ListCollectionNamesAsync().ToListAsync());
    }

    [Fact]
    public async Task CreatingCollections_WhileDisposingTheStore_LeavesNothingBehind()
    {
        for (int round = 0; round < 30 * Stress.Factor; round++)
        {
            var store = new FaissVectorStore();
            using var started = new ManualResetEventSlim();

            Task creators = Stress.InParallelAsync(4, async worker =>
            {
                started.Set();
                for (int i = 0; i < 50; i++)
                {
                    try
                    {
                        await store.GetCollection<string, Note>($"notes-{worker}-{i}").EnsureCollectionExistsAsync();
                    }
                    catch (ObjectDisposedException)
                    {
                        return;
                    }
                }
            });

            Assert.True(started.Wait(TimeSpan.FromSeconds(30)));
            store.Dispose();
            await creators;

            Assert.Empty(await store.ListCollectionNamesAsync().ToListAsync());
        }
    }
}
