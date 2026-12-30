using Faiss.Tests.Infrastructure;
using Xunit;
using Xunit.Sdk;
using Xunit.v3;

[assembly: TestCollectionOrderer(typeof(LeakCheckLastOrderer))]

namespace Faiss.Tests.Infrastructure;

[Collection(CollectionName)]
public sealed class HandleLeakTests(HandleLeakDetector detector)
{
    public const string CollectionName = "LeakCheck";

    [Fact]
    public void EveryHandle_WasDisposed() => detector.AssertNothingForgotten();
}

// Collections without parallelization run after the parallel ones
[CollectionDefinition(HandleLeakTests.CollectionName, DisableParallelization = true)]
public sealed class LeakCheckCollection;

public sealed class LeakCheckLastOrderer : ITestCollectionOrderer
{
    public IReadOnlyCollection<TTestCollection> OrderTestCollections<TTestCollection>(IReadOnlyCollection<TTestCollection> testCollections)
        where TTestCollection : ITestCollection
        => testCollections.OrderBy(collection => collection.TestCollectionDisplayName == HandleLeakTests.CollectionName).ToArray();
}
