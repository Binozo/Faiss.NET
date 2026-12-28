namespace Faiss.VectorData.Tests.Infrastructure;

/// <summary>Set the environment variable FAISS_STRESS to a number to multiply the work of the randomized and the concurrency tests.</summary>
internal static class Stress
{
    public static int Factor { get; } = int.TryParse(Environment.GetEnvironmentVariable("FAISS_STRESS"), out int factor) && factor > 1 ? factor : 1;

    /// <summary>
    /// Starts all workers at once and throws the first failure. Each one gets its own thread: collections work synchronously,
    /// so on a machine with few cores the thread pool would run some workers only after others are done.
    /// </summary>
    public static async Task InParallelAsync(int workers, Func<int, Task> work)
    {
        using var start = new ManualResetEventSlim();
        Task[] tasks = Enumerable.Range(0, workers).Select(worker => Task.Factory.StartNew(() =>
        {
            start.Wait();
            work(worker).GetAwaiter().GetResult();
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();

        start.Set();
        await Task.WhenAll(tasks);
    }
}
