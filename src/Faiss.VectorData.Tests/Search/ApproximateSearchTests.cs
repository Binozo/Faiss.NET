using System.Diagnostics;
using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Search;

public class ApproximateSearchTests
{
    private static Entry[] CreateClusteredEntries(string distance, int count, int dimensions = TestCollection.DefaultDimensions)
        => TestVectors.Clustered(seed: 1, distance, count, dimensions).Select((vector, id) => new Entry(id, Tag: id % 100, vector)).ToArray();

    [Theory]
    [MemberData(nameof(IndexCases.Approximate), MemberType = typeof(IndexCases))]
    public async Task Search_FindsMostOfTheTrueNeighbors(string kind, string distance)
    {
        const int dimensions = 32, top = 10, queries = 50;
        var all = CreateClusteredEntries(distance, count: 5000 + queries, dimensions);
        var entries = all[..5000];
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries, dimensions);

        int found = 0;
        foreach (Array query in all[5000..].Select(entry => entry.Vector))
        {
            var hits = await collection.SearchAsync(query, top);
            collection.AssertCorrect(entries, hits, exact: false, query, top);

            double worstAllowed = Oracle.RankedScores(distance, query, entries)[top - 1];
            found += hits.Count(hit => Oracle.IsAtLeast(distance, hit.Score, worstAllowed, collection.Tolerance));
        }

        double recall = (double)found / (top * queries);
        Assert.True(recall >= 0.9, $"Only {recall:P1} of the true neighbors were found.");
    }

    [Theory]
    [MemberData(nameof(IndexCases.Approximate), MemberType = typeof(IndexCases))]
    public async Task Search_WhenFewRecordsAreLeft_FindsThemAll(string kind, string distance)
    {
        var entries = CreateClusteredEntries(distance, count: 3000);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        await collection.DeleteAsync(entries[..2990].Select(entry => entry.Id).ToArray());

        Array query = entries[0].Vector;
        collection.AssertCorrect(entries[2990..], await collection.SearchAsync(query, top: 10), exact: true, query, top: 10);
    }

    [Theory]
    [MemberData(nameof(IndexCases.Approximate), MemberType = typeof(IndexCases))]
    public async Task Search_WhenFewRecordsMatchTheFilter_FindsThemAll(string kind, string distance)
    {
        var entries = CreateClusteredEntries(distance, count: 3000);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        Array query = entries[0].Vector;
        collection.AssertCorrect(entries, await collection.SearchAsync(query, top: 30, tag: 42), exact: true, query, top: 30, tag: 42);
    }

    [Theory]
    [MemberData(nameof(IndexCases.Hnsw), MemberType = typeof(IndexCases))]
    public async Task Hnsw_WithManyDuplicates_StillFindsEverything(string kind, string distance)
    {
        var entries = CreateClusteredEntries(distance, count: 1500);
        for (int i = 0; i < 1400; i++)
            entries[i] = entries[i] with { Vector = entries[0].Vector };

        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        Array query = entries[1450].Vector;
        collection.AssertCorrect(entries, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
        collection.AssertCorrect(entries, await collection.SearchAsync(query, top: 15, tag: 42), exact: true, query, top: 15, tag: 42);
    }

    [Theory]
    [MemberData(nameof(IndexCases.Hnsw), MemberType = typeof(IndexCases))]
    public async Task Hnsw_UpdatingTheSameRecordAgainAndAgain_KeepsOneVersion(string kind, string distance)
    {
        var versions = CreateClusteredEntries(distance, count: 300);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, []);

        foreach (var version in versions)
            await collection.UpsertAsync([version with { Id = 1 }]);

        Entry[] expected = [versions[^1] with { Id = 1 }];
        collection.AssertCorrect(expected, await collection.SearchAsync(versions[0].Vector, top: 10), exact: true, versions[0].Vector, top: 10);
    }

    [Theory]
    [MemberData(nameof(IndexCases.Ivf), MemberType = typeof(IndexCases))]
    public async Task Ivf_KeepsEverythingWhenItGetsTrained(string kind, string distance)
    {
        // The last vector that still fits into the flat index, the one that triggers the training and the first one after it
        const int threshold = IndexCases.IvfTrainingThreshold;
        var entries = CreateClusteredEntries(distance, threshold + 1);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries[..(threshold - 1)]);
        Array query = entries[5].Vector;

        for (int count = threshold - 1; count <= entries.Length; count++)
        {
            if (count >= threshold)
                await collection.UpsertAsync([entries[count - 1]]);
            await collection.Training;

            var stored = entries[..count];
            collection.AssertCorrect(stored, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
            Assert.Equal(entries[count - 1].Vector, (await collection.GetAsync(count - 1))!.Vector);
        }
    }

    [Theory]
    [MemberData(nameof(IndexCases.Ivf), MemberType = typeof(IndexCases))]
    public async Task Ivf_OnlyLooksAtAllVectorsUntilItIsTrained(string kind, string distance)
    {
        const int dimensions = 32, top = 50;

        // One cluster per vector means that there is no structure, so the true neighbors are spread over all lists
        const int count = IndexCases.IvfTrainingThreshold;
        var entries = TestVectors.Clustered(seed: 1, distance, count, dimensions, clusters: count).Select((vector, id) => new Entry(id, 0, vector)).ToArray();

        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries[..^1], dimensions);
        Assert.Equal(1, await RecallAsync(entries[..^1]));

        await collection.UpsertAsync([entries[^1]]);
        await collection.Training;
        Assert.InRange(await RecallAsync(entries), 0.3, 0.99);

        async Task<double> RecallAsync(Entry[] stored)
        {
            int found = 0;
            foreach (var query in stored[..50])
            {
                double worstAllowed = Oracle.RankedScores(distance, query.Vector, stored)[top - 1];
                found += (await collection.SearchAsync(query.Vector, top)).Count(hit => Oracle.IsAtLeast(distance, hit.Score, worstAllowed, collection.Tolerance));
            }

            return found / (50.0 * top);
        }
    }

    /// <summary>The training is stopped right before the new index takes over, so it is certain that all of this happens in between.</summary>
    [Theory]
    [MemberData(nameof(IndexCases.Ivf), MemberType = typeof(IndexCases))]
    public async Task Ivf_CanBeSearchedAndModifiedDuringTheTraining(string kind, string distance)
    {
        var trained = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var resume = new ManualResetEventSlim();
        using var collection = TestCollection.Create(kind, distance, onIndexTrained: () =>
        {
            trained.TrySetResult();
            resume.Wait(TimeSpan.FromSeconds(15));
        });
        await collection.EnsureExistsAsync();

        var entries = CreateClusteredEntries(distance, count: 1300);
        var expected = entries[..1000].ToDictionary(entry => entry.Id);
        await collection.UpsertAsync(expected.Values);
        await trained.Task.WaitAsync(TimeSpan.FromMinutes(1));

        // Add, delete, replace, and also delete something that was only just added
        await collection.UpsertAsync(entries[1000..]);
        int[] deleted = [3, 500, 999, 1001];
        await collection.DeleteAsync(deleted);
        Entry replaced = entries[7] with { Tag = 1234, Vector = entries[1299].Vector };
        await collection.UpsertAsync([replaced]);

        expected = entries.Where(entry => !deleted.Contains(entry.Id)).ToDictionary(entry => entry.Id);
        expected[7] = replaced;

        Task training = collection.Training;
        Assert.False(training.IsCompleted);
        await AssertCompleteAsync();

        resume.Set();
        await training;
        await AssertCompleteAsync();

        async Task AssertCompleteAsync()
        {
            foreach (Array query in new[] { entries[3].Vector, entries[1299].Vector })
                collection.AssertCorrect(expected.Values, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
            foreach (int id in new[] { 0, 3, 7, 1001, 1002 })
                Assert.Equal(expected.GetValueOrDefault(id)?.Vector, (await collection.GetAsync(id))?.Vector);
        }
    }

    [Fact]
    public async Task Ivf_TrainingDoesNotBlockOtherCalls()
    {
        const int dimensions = 256;
        const string distance = DistanceFunction.EuclideanDistance;
        var entries = CreateClusteredEntries(distance, count: 20_000, dimensions);
        using var collection = TestCollection.Create(IndexKind.IvfFlat, distance, dimensions, batchSize: entries.Length);
        await collection.EnsureExistsAsync();

        await collection.UpsertAsync(entries);
        Task training = collection.Training;
        var total = Stopwatch.StartNew();
        TimeSpan slowest = TimeSpan.Zero;
        while (!training.IsCompleted)
        {
            var call = Stopwatch.StartNew();
            await collection.SearchAsync(entries[0].Vector, top: 5);
            await collection.UpsertAsync([entries[1]]);
            slowest = call.Elapsed > slowest ? call.Elapsed : slowest;
        }

        Assert.True(slowest < total.Elapsed / 2, $"The training took {total.Elapsed}, and a search together with an upsert took up to {slowest}.");
    }

    [Fact]
    public async Task Ivf_WhenTheTrainingFails_KeepsWorkingAndTriesAgainLater()
    {
        int trainings = 0;
        using var collection = TestCollection.Create(IndexKind.IvfFlat, DistanceFunction.EuclideanDistance, onIndexTrained: () =>
        {
            if (++trainings == 1)
                throw new InvalidOperationException("Provoked by a test.");
        });
        await collection.EnsureExistsAsync();
        var entries = CreateClusteredEntries(DistanceFunction.EuclideanDistance, count: 2000);

        foreach (var (count, expectedTrainings) in new[] { (1000, 1), (1999, 1), (2000, 2) })
        {
            await collection.UpsertAsync(entries[..count]);
            await collection.Training;

            Assert.Equal(expectedTrainings, trainings);
            collection.AssertCorrect(entries[..count], await collection.SearchAsync(entries[0].Vector, int.MaxValue), exact: true, entries[0].Vector, int.MaxValue);
        }
    }

    [Fact]
    public async Task Ivf_IsTrainedAgainWhenItHasGrownFourfold()
    {
        int trainings = 0;
        using var collection = TestCollection.Create(IndexKind.IvfFlat, DistanceFunction.EuclideanDistance, onIndexTrained: () => trainings++);
        await collection.EnsureExistsAsync();
        var entries = CreateClusteredEntries(DistanceFunction.EuclideanDistance, count: 4000);

        foreach (var (count, expectedTrainings) in new[] { (999, 1), (3995, 1), (3996, 2), (4000, 2) })
        {
            await collection.UpsertAsync(entries[..count]);
            await collection.Training;
            Assert.Equal(expectedTrainings, trainings);
        }

        collection.AssertCorrect(entries, await collection.SearchAsync(entries[0].Vector, int.MaxValue), exact: true, entries[0].Vector, int.MaxValue);
    }

    [Fact]
    public async Task Ivf_WhenItGrowsFourfoldDuringTheTraining_IsTrainedAgainRightAway()
    {
        int trainings = 0;
        using var resume = new ManualResetEventSlim();
        using var collection = TestCollection.Create(IndexKind.IvfFlat, DistanceFunction.EuclideanDistance, onIndexTrained: () =>
        {
            Interlocked.Increment(ref trainings);
            resume.Wait(TimeSpan.FromMinutes(1));
        });
        await collection.EnsureExistsAsync();
        var entries = CreateClusteredEntries(DistanceFunction.EuclideanDistance, count: 5000);

        await collection.UpsertAsync(entries[..1000]);
        SpinWait.SpinUntil(() => Volatile.Read(ref trainings) == 1, TimeSpan.FromMinutes(1));
        await collection.UpsertAsync(entries[1000..]);
        resume.Set();
        await collection.Training;

        Assert.Equal(2, trainings);
        collection.AssertCorrect(entries, await collection.SearchAsync(entries[0].Vector, int.MaxValue), exact: true, entries[0].Vector, int.MaxValue);
    }

    [Theory]
    [InlineData(DistanceFunction.EuclideanDistance)]
    [InlineData(DistanceFunction.DotProductSimilarity)]
    public async Task Ivf_IsTrainedAgainWhenHalfOfItIsDeleted(string distance)
    {
        int trainings = 0;
        using var collection = TestCollection.Create(IndexKind.IvfFlat, distance, onIndexTrained: () => trainings++);
        await collection.EnsureExistsAsync();
        var entries = CreateClusteredEntries(distance, count: 3000);
        await collection.UpsertAsync(entries);
        await collection.Training;

        // By replacing: 1499 of 4499 vectors are deleted, then 3000 of 6000
        await ExpectTrainingsAsync(1, entries, () => collection.UpsertAsync(entries[..1499]));
        await ExpectTrainingsAsync(2, entries, () => collection.UpsertAsync(entries[1499..]));

        // By deleting, counted from the last training
        await ExpectTrainingsAsync(2, entries[1499..], () => DeleteAsync(entries[..1499]));
        await ExpectTrainingsAsync(3, entries[1500..], () => DeleteAsync(entries[1499..1500]));

        // Too few are left for a training, and then none at all
        await ExpectTrainingsAsync(4, entries[2900..], () => DeleteAsync(entries[1500..2900]));
        await ExpectTrainingsAsync(4, [], () => DeleteAsync(entries[2900..]));
        await ExpectTrainingsAsync(5, entries, () => collection.UpsertAsync(entries));

        Task DeleteAsync(Entry[] deleted) => collection.DeleteAsync(deleted.Select(entry => entry.Id).ToArray());

        async Task ExpectTrainingsAsync(int expected, Entry[] stored, Func<Task> change)
        {
            await change();
            await collection.Training;

            Assert.Equal(expected, trainings);
            Array query = entries[2950].Vector;
            collection.AssertCorrect(stored, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
            foreach (var entry in stored)
                Assert.Equal(entry.Vector, (await collection.GetAsync(entry.Id))!.Vector);
        }
    }

    [Fact]
    public async Task Ivf_WhenEverythingIsDeletedDuringTheTraining_KeepsWorking()
    {
        const string distance = DistanceFunction.EuclideanDistance;
        var entries = CreateClusteredEntries(distance, count: 1000);
        TestCollection? collection = null;
        int trainings = 0;
        using var created = collection = TestCollection.Create(IndexKind.IvfFlat, distance, onIndexTrained: () =>
        {
            if (++trainings == 1)
                collection!.DeleteAsync(entries.Select(entry => entry.Id).ToArray()).GetAwaiter().GetResult();
        });
        await collection.EnsureExistsAsync();
        await collection.UpsertAsync(entries);
        await collection.Training.WaitAsync(TimeSpan.FromMinutes(1));

        Assert.Equal(2, trainings);
        Assert.Empty(await collection.SearchAsync(entries[0].Vector, top: 10));

        await collection.UpsertAsync(entries[..5]);
        collection.AssertCorrect(entries[..5], await collection.SearchAsync(entries[0].Vector, top: 10), exact: true, entries[0].Vector, top: 10);
    }

    [Fact]
    public async Task Ivf_WhenEverythingIsDeletedBeforeSampling_KeepsWorkingWithoutError()
    {
        const string distance = DistanceFunction.EuclideanDistance;
        var entries = CreateClusteredEntries(distance, count: 1000);
        TestCollection? collection = null;
        int sampled = 0;
        int swapped = 0;
        using var created = collection = TestCollection.Create(
            IndexKind.IvfFlat,
            distance,
            onBeforeTraining: () =>
            {
                if (Interlocked.Increment(ref sampled) == 1)
                    collection!.DeleteAsync(entries.Select(entry => entry.Id).ToArray()).GetAwaiter().GetResult();
            },
            onIndexTrained: () => Interlocked.Increment(ref swapped));

        await collection.EnsureExistsAsync();
        await collection.UpsertAsync(entries);
        await collection.Training.WaitAsync(TimeSpan.FromMinutes(1));

        Assert.Equal(1, sampled);
        Assert.Equal(1, swapped);
        Assert.Empty(await collection.SearchAsync(entries[0].Vector, top: 10));

        await collection.UpsertAsync(entries[..5]);
        collection.AssertCorrect(entries[..5], await collection.SearchAsync(entries[0].Vector, top: 10), exact: true, entries[0].Vector, top: 10);

        // Because the fallback installed a flat index, reaching the threshold again must trigger training
        await collection.UpsertAsync(entries);
        await collection.Training.WaitAsync(TimeSpan.FromMinutes(1));
        Assert.Equal(2, swapped);
        collection.AssertCorrect(entries, await collection.SearchAsync(entries[0].Vector, int.MaxValue), exact: true, entries[0].Vector, int.MaxValue);
    }

    [Theory]
    [MemberData(nameof(IndexCases.Ivf), MemberType = typeof(IndexCases))]
    public async Task Ivf_WithAllIdenticalZeroVectors_TrainsAndSearchesCorrectly(string kind, string distance)
    {
        const int count = IndexCases.IvfTrainingThreshold + 64;
        var entries = Enumerable.Range(0, count).Select(id =>
        {
            Array vector = distance == DistanceFunction.HammingDistance
                ? new byte[TestCollection.DefaultDimensions]
                : new float[TestCollection.DefaultDimensions];
            return new Entry(id, id % 5, vector);
        }).ToArray();

        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries);

        Array query = entries[0].Vector;
        collection.AssertCorrect(entries, await collection.SearchAsync(query, top: 10), exact: true, query, top: 10);
        Assert.Equal(entries[0].Vector, (await collection.GetAsync(0))!.Vector);
    }

    [Fact]
    public async Task Hnsw_EfSearch_TradesSpeedForAccuracy()
    {
        const int dimensions = 32, top = 5;
        const string distance = DistanceFunction.EuclideanDistance;

        // No structure at all, so that neighbors are hard to find
        var entries = TestVectors.Clustered(seed: 1, distance, count: 5000, dimensions, clusters: 5000).Select((vector, id) => new Entry(id, 0, vector)).ToArray();
        using var store = new FaissVectorStore();
        using var exact = await TestCollection.CreateWithAsync(IndexKind.Flat, distance, entries, dimensions);
        using var normal = TestCollection.Create(IndexKind.Hnsw, distance, dimensions, store);
        using var fast = TestCollection.Create(IndexKind.Hnsw, distance, dimensions, store, hnswEfSearch: 1);
        await normal.EnsureExistsAsync();
        await normal.UpsertAsync(entries);

        Assert.InRange(await GetRecallAsync(fast), 0.3, 0.85);
        Assert.InRange(await GetRecallAsync(normal), 0.95, 1);

        async Task<double> GetRecallAsync(TestCollection collection)
        {
            int found = 0;
            Array[] queries = TestVectors.Clustered(seed: 2, distance, count: 100, dimensions, clusters: 100).ToArray();
            foreach (Array query in queries)
            {
                var expected = (await exact.SearchAsync(query, top)).Select(hit => hit.Id);
                found += (await collection.SearchAsync(query, top)).Select(hit => hit.Id).Intersect(expected).Count();
            }

            return found / (double)(queries.Length * top);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Hnsw_InvalidEfSearch_IsRejected(int efSearch)
        => Assert.Throws<ArgumentOutOfRangeException>(() => new FaissCollectionOptions { HnswEfSearch = efSearch });

    [Fact]
    public async Task Ivf_SearchRatio_TradesSpeedForAccuracy()
    {
        const int dimensions = 32, top = 10;
        const string distance = DistanceFunction.EuclideanDistance;

        // No structure at all, which is the worst case for IVF
        var entries = TestVectors.Clustered(seed: 1, distance, count: 5000, dimensions, clusters: 5000).Select((vector, id) => new Entry(id, 0, vector)).ToArray();
        using var store = new FaissVectorStore();
        using var fast = TestCollection.Create(IndexKind.IvfFlat, distance, dimensions, store, ivfSearchRatio: 0.01);
        using var exact = TestCollection.Create(IndexKind.IvfFlat, distance, dimensions, store, ivfSearchRatio: 1);
        await fast.EnsureExistsAsync();
        await fast.UpsertAsync(entries);
        await fast.Training;

        int found = 0;
        foreach (Array query in entries[..50].Select(entry => entry.Vector))
        {
            var hits = await exact.SearchAsync(query, top);
            exact.AssertCorrect(entries, hits, exact: true, query, top);
            found += (await fast.SearchAsync(query, top)).Select(hit => hit.Id).Intersect(hits.Select(hit => hit.Id)).Count();
        }

        Assert.InRange(found, 50, 450);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Ivf_InvalidSearchRatio_IsRejected(double ratio)
        => Assert.Throws<ArgumentOutOfRangeException>(() => new FaissCollectionOptions { IvfSearchRatio = ratio });

    [Theory]
    [MemberData(nameof(IndexCases.Ivf), MemberType = typeof(IndexCases))]
    public async Task Ivf_AfterTraining_CanBeModified(string kind, string distance)
    {
        var entries = CreateClusteredEntries(distance, count: 2000);
        using var collection = await TestCollection.CreateWithAsync(kind, distance, entries[..1500]);
        Array query = entries[5].Vector;

        int[] deleted = Enumerable.Range(0, 1500).Where(id => id % 3 == 0).ToArray();
        await collection.DeleteAsync(deleted);
        await collection.UpsertAsync(entries[1500..]);
        await collection.UpsertAsync([entries[1] with { Vector = entries[1999].Vector }]);

        var expected = entries.Where(entry => entry.Id >= 1500 || entry.Id % 3 != 0).ToArray();
        expected[0] = expected[0] with { Vector = entries[1999].Vector };
        Assert.Equal(1, expected[0].Id);

        collection.AssertCorrect(expected, await collection.SearchAsync(query, int.MaxValue), exact: true, query, int.MaxValue);
        foreach (var entry in expected)
            Assert.Equal(entry.Vector, (await collection.GetAsync(entry.Id))!.Vector);

        // Shrinking below the training threshold must not matter anymore
        await collection.DeleteAsync(expected[3..].Select(entry => entry.Id).ToArray());
        collection.AssertCorrect(expected[..3], await collection.SearchAsync(query, top: 10), exact: true, query, top: 10);
    }
}
