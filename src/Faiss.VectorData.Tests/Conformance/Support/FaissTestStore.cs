using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance.Support;

internal sealed class FaissTestStore : TestStore
{
    public static FaissTestStore Instance { get; } = new();

    private FaissTestStore() { }

    protected override Task StartAsync()
    {
        DefaultVectorStore = new FaissVectorStore();
        return Task.CompletedTask;
    }
}
