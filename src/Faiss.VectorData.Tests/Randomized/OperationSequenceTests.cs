using Faiss.VectorData.Tests.Infrastructure;

namespace Faiss.VectorData.Tests.Randomized;

/// <summary>
/// Runs random sequences of operations and compares every answer with a trivial model. A failing sequence gets reduced
/// to the few steps that are necessary to see the failure.
/// </summary>
public class OperationSequenceTests
{
    private const int Length = 60;
    private static readonly int Sequences = 5 * Stress.Factor;

    [Theory]
    [MemberData(nameof(IndexCases.All), MemberType = typeof(IndexCases))]
    public async Task Collection_BehavesLikeADictionaryWithBruteForceSearch(string kind, string distance)
    {
        for (int seed = 0; seed < Sequences; seed++)
        {
            var random = new Random(seed);
            Operation[] operations = Enumerable.Range(0, Length).Select(_ => Operation.Next(random, kind)).ToArray();

            // Half of the sequences continue while an IVF index is still being trained
            bool awaitTraining = seed % 2 == 0;
            if (await RunAsync(kind, distance, operations, awaitTraining) is not { } failure)
                continue;

            operations = await ReduceAsync(operations, async candidate => await RunAsync(kind, distance, candidate, awaitTraining) is not null);
            failure = await RunAsync(kind, distance, operations, awaitTraining) ?? failure;
            Assert.Fail($"{kind} with {distance}, seed {seed}, reduced to {operations.Length} steps:\n  {string.Join("\n  ", operations.AsEnumerable())}\n\n{failure}");
        }
    }

    [Fact]
    public async Task Reduce_KeepsOnlyWhatIsNecessary()
    {
        Operation[] operations = Enumerable.Range(0, 50).Select(Operation (id) => new Operation.Get(id)).ToArray();

        var reduced = await ReduceAsync(operations, candidate => Task.FromResult(candidate.Contains(operations[7]) && candidate.Contains(operations[31])));

        Assert.Equal([operations[7], operations[31]], reduced);
    }

    private static async Task<Exception?> RunAsync(string kind, string distance, Operation[] operations, bool awaitTraining)
    {
        using var collection = TestCollection.Create(kind, distance);
        var model = new Dictionary<int, Entry>();
        try
        {
            await collection.EnsureExistsAsync();
            foreach (var operation in operations)
            {
                await operation.ApplyAsync(collection, model);
                if (awaitTraining)
                    await collection.Training;
            }

            return null;
        }
        catch (Exception exception)
        {
            return exception;
        }
    }

    /// <summary>Leaves out ever smaller parts as long as it still fails.</summary>
    private static async Task<Operation[]> ReduceAsync(Operation[] operations, Func<Operation[], Task<bool>> fails)
    {
        for (int size = operations.Length / 2; size > 0;)
        {
            bool reduced = false;
            for (int start = 0; start < operations.Length;)
            {
                Operation[] candidate = [.. operations[..start], .. operations[Math.Min(start + size, operations.Length)..]];
                if (await fails(candidate))
                {
                    operations = candidate;
                    reduced = true;
                }
                else
                    start += size;
            }

            if (!reduced || size > 1)
                size /= 2;
        }

        return operations;
    }
}
